"""Single-axis arms of the method, each changing one thing (selected in ``raag.method.episode``).

``replay_gr_gen``      -- the relational retrieval stage by stage (gripper-object until the object is held, then
                          object-receptacle), but the matched memory's recorded actions are replayed open-loop
                          instead of guiding the frozen policy (RAAG_METHOD=replay_gr).
``replay_look_gen``    -- no geometry at all: one memory chosen by how the object looks, its recorded actions
                          replayed open-loop from its first step (RAAG_METHOD=replay_look).
``ram_gen``            -- the visual-servoing row (RAM-style explicit affordance transfer, no policy action):
                          servo to the retrieved success's retargeted pre-grasp, grasp and release poses
                          (RAAG_METHOD=ram, with RAAG_FUSE_MODE=servo).
``approach_vla_gen``   -- the frozen policy makes the approach with no memory; the interaction stages take
                          over once the gripper is near the object (RAAG_SKIP_LOCALIZE=1).
Memory selection (RAAG_MEM_SELECT, below) -- which stored trajectories the retrieval may return.
(The hand-off after the approach, RAAG_HANDOFF_AFTER_LOCALIZE=1, is ``raag.method.episode``'s.)

All are generators with the pipeline's contract (yield Vla / Step).
"""
from __future__ import annotations

import os

import numpy as np

from raag.core.geometry import dxy_world
from raag.method.lockstep import EnvHorizonEnd, Step, Vla

REPLAY_STEPS = 2   # recorded steps replayed per re-query


def _horizontal_gap(relobs):
    """Metres between the gripper and the object on the table plane; inf when the object is unreadable."""
    og = np.asarray(getattr(relobs, "obj_ground_xy", None), float) if relobs is not None else None
    eef = np.asarray(getattr(relobs, "eef_pose", None), float) if relobs is not None else None
    if og is None or eef is None or og.size < 2 or eef.size < 2 or not np.all(np.isfinite(og[:2])):
        return float("inf")
    return dxy_world(og, eef)


def replay_gr_gen(scene, policy, index, obs, env_i=0, collect_frames=True, max_steps=80, tindex=None,
                  allowed=None, tallowed=None):
    """Retrieve with the method's relational keys, stage by stage (the gripper-object relation, ``index``, until
    the object is held, then the object-receptacle relation, ``tindex``), and replay the matched trajectory's
    recorded actions open-loop, REPLAY_STEPS per re-query.

    Held: the last replayed action closed the gripper and the object sits at the gripper (``obj_in_hand``). A match
    on a trajectory's last frame (after its last action) replays that action; a re-query without a match keeps the
    trajectory in hand running, and the episode ends early only when it has no action left."""
    from raag.method.transport_guide import obj_in_hand
    robot = getattr(scene, "robot", None)
    relobs0 = scene.annotate(obs, env_i)
    frames = [scene.rgb_frame(obs, env_i)] if collect_frames else []
    steps, success = 0, False
    cache = {}
    commanded_closed = False   # the last replayed action closes the gripper
    cur = None                 # the trajectory being replayed: (its actions, the next frame)

    while steps < max_steps and not success:
        relobs = scene.annotate(obs, env_i)
        held = (tindex is not None and len(tindex) > 0 and commanded_closed and obj_in_hand(relobs, robot))
        idx = tindex if held else index
        m = idx.match(relobs, allowed=tallowed if held else allowed)
        j, f = int(m["sample"]), int(m["frame"])
        if j >= 0 and f >= 0:
            if (id(idx.bank), j) not in cache:
                cache[(id(idx.bank), j)] = np.asarray(idx.bank.load(j).get("actions"), np.float32)
            acts = cache[(id(idx.bank), j)]
            if acts.ndim == 2 and len(acts):
                # a match on a trajectory's last frame (after its last action) replays that action
                cur = (acts, min(f, len(acts) - 1))
        # no match (the object unreadable this frame): the trajectory in hand goes on; the episode ends only when
        # nothing is left to replay
        if cur is None or cur[1] >= len(cur[0]):
            break
        acts, f = cur
        n = 0
        while n < REPLAY_STEPS and f + n < len(acts):
            obs = yield Step(acts[f + n])
            commanded_closed = bool(policy.is_close_cmd(acts[f + n])) if policy is not None else False
            n += 1
            steps += 1
            if collect_frames:
                frames.append(scene.rgb_frame(obs, env_i))
            if scene.success(env_i):
                success = True
                break
            if steps >= max_steps:
                break
        cur = (acts, f + n)

    status = "success" if success else "maxsteps"
    trace = {"status": "replay_gr", "metrics": [], "target": {}, "frames": frames, "obs": obs}
    ttrace = {"status": status, "success": success, "frames": frames, "metrics": [], "obs": obs}
    return relobs0, trace, None, ttrace, []


def replay_look_gen(scene, policy, index, obs, env_i=0, collect_frames=True, max_steps=80, allowed=None):
    """Replay without geometric retrieval: the stored success whose first-frame object looks most like the current
    one (``look_sample``), its recorded actions replayed open-loop from its first step."""
    bank = index.bank
    relobs0 = scene.annotate(obs, env_i)
    frames = [scene.rgb_frame(obs, env_i)] if collect_frames else []
    crop = scene.frame_obs(obs, i=env_i)[1]
    j, cos = look_sample(bank, policy.encode_crops(crop[None])[0], allowed)
    acts = np.asarray(bank.load(j).get("actions"), np.float32)
    print(f"[replay_look] env {env_i}: sample {j} (cosine {cos:.3f}), {len(acts)} recorded steps", flush=True)
    steps, success = 0, False
    for a in acts[:max_steps]:
        obs = yield Step(a)
        steps += 1
        if collect_frames:
            frames.append(scene.rgb_frame(obs, env_i))
        if scene.success(env_i):
            success = True
            break
    status = "success" if success else "maxsteps"
    trace = {"status": "replay_look", "metrics": [], "target": {"sample": int(j)}, "frames": frames, "obs": obs}
    ttrace = {"status": status, "success": success, "frames": frames, "metrics": [], "obs": obs}
    return relobs0, trace, None, ttrace, []


def _servo_to(scene, obs, env_i, target, grip, frames, collect_frames, steps, max_steps, tol=0.005, cap=12):
    """Servo the gripper straight to world point ``target`` with the gripper channel held at ``grip``; stops within
    ``tol``, after ``cap`` steps, on success or at ``max_steps``. Returns (obs, steps)."""
    robot = getattr(scene, "robot", None)
    gi = int(getattr(robot, "grip_idx", 6))
    for _ in range(cap):
        e = np.asarray(scene.annotate(obs, env_i).eef_pose, float)[:3]
        if np.linalg.norm(e - target) <= tol or steps >= max_steps or scene.success(env_i):
            break
        a = np.asarray(scene.servo_action(target, None, i=env_i), np.float32).reshape(-1)
        a[gi] = grip
        obs = yield Step(a)
        steps += 1
        if collect_frames:
            frames.append(scene.rgb_frame(obs, env_i))
    return obs, steps


def _hold(scene, obs, env_i, grip, n, frames, collect_frames, steps, max_steps):
    a = np.zeros(int(getattr(scene, "action_dim", 7)), np.float32)
    a[int(getattr(getattr(scene, "robot", None), "grip_idx", 6))] = grip
    for _ in range(n):
        if steps >= max_steps or scene.success(env_i):
            break
        obs = yield Step(a)
        steps += 1
        if collect_frames:
            frames.append(scene.rgb_frame(obs, env_i))
    return obs, steps


def _first_finite(xy, upto=None):
    """The first finite row of a (T, 2) ground estimate (a thing that stands still: its first clean view), or None."""
    xy = np.asarray(xy, float)[:upto]
    ok = np.all(np.isfinite(xy), axis=1)
    return xy[ok][0] if ok.any() else None


def ram_gen(scene, guide, obs, env_i=0, collect_frames=True, max_steps=80, lift=0.08):
    """``_ram_gen`` with the step budget handled: when the driver ends the episode mid-way, the environment's own
    verdict on the last step is the result (as for every other arm)."""
    relobs0 = scene.annotate(obs, env_i)
    try:
        return (yield from _ram_gen(scene, guide, obs, relobs0, env_i=env_i, collect_frames=collect_frames,
                                    max_steps=max_steps, lift=lift))
    except EnvHorizonEnd:
        succ = bool(scene.success(env_i))
        trace = getattr(guide, "_live_trace", None) or {"status": "horizon", "metrics": [], "target": {}, "frames": []}
        trace.setdefault("status", "horizon")
        ttrace = {"stage": "transport", "status": "success" if succ else "horizon", "success": succ, "metrics": [],
                  "frames": [], "loops": [], "obs": obs}
        return relobs0, trace, None, ttrace, []


def _ram_gen(scene, guide, obs, relobs0, env_i=0, collect_frames=True, max_steps=80, lift=0.08):
    """The visual-servoing row: RAM-style explicit transfer of ONE retrieved success's affordances, reached by
    servoing, with no action from the policy. The localization stage (built with fuse_mode servo) retrieves a
    success by the relational key and servos to its retargeted pre-grasp pose; the gripper then servos to that
    success's retargeted GRASP pose (its gripper at the close, relative to its object, set on the current object
    estimate), closes and lifts, then servos to the same success's retargeted RELEASE pose (its gripper at the
    release, relative to its receptacle, set on the current receptacle's first clean estimate) and opens. One memory,
    one attempt: no contact stage, no grasp check, no retry, no finishing by the policy."""
    from raag.core.embodiment import open_action
    from raag.core.geometry import dxyz_of, eef_xyz_from_dxyz, table_z_of
    robot = getattr(scene, "robot", None)
    gi = int(getattr(robot, "grip_idx", 6))
    g_open = float(open_action(robot)[gi])
    g_close = -g_open
    tgt0 = getattr(relobs0, "tgt_ground_xy", None)
    trace = yield from guide.run_gen(obs, max_steps=min(64, max_steps), collect_frames=collect_frames)
    obs = trace.get("obs", obs)
    steps = int(max([m.get("step", 0) for m in trace.get("metrics", [])] or [0]))
    frames = list(trace.get("frames", []))
    ttrace = {"stage": "transport", "status": "ram_no_grasp", "success": False, "metrics": [], "frames": frames,
              "loops": [], "obs": obs}
    tgt = trace.get("target") or {}
    if trace.get("status") != "reached" or tgt.get("sample") is None or int(tgt["sample"]) < 0:
        ttrace["success"] = bool(scene.success(env_i))
        return relobs0, trace, None, ttrace, []
    # grasp pose: the matched success's gripper at its close, relative to its object at the endpoint frame
    d = guide.index.bank.load(int(tgt["sample"]))
    eef_m = np.asarray(d["eef_pose"], float)
    cf, k = min(int(d["close_f"]), len(eef_m) - 1), int(tgt["endpoint_frame"])
    ground_m = np.asarray(d["obj_ground_xy"], float)[k]
    if not np.all(np.isfinite(ground_m)):               # (hidden at that frame: the object's first clean view)
        ground_m = _first_finite(d["obj_ground_xy"], max(cf, 1))
    ro = scene.annotate(obs, env_i)
    og = guide._obj_ground(ro)
    q_now = np.asarray(ro.eef_pose, float)[3:7]
    grasp_xyz = (eef_xyz_from_dxyz(og, table_z_of(ro), dxyz_of(eef_m[cf], ground_m, table_z_of(d)), q_now)
                 if ground_m is not None and og is not None else None)
    if grasp_xyz is None or not np.all(np.isfinite(grasp_xyz)):
        ttrace["success"] = bool(scene.success(env_i))
        return relobs0, trace, None, ttrace, []
    gtrace = {"stage": "grasp", "status": "ram", "grasp_xyz": np.round(grasp_xyz, 4).tolist(), "metrics": [],
              "frames": [], "loops": []}
    obs, steps = yield from _servo_to(scene, obs, env_i, grasp_xyz, g_open, frames, collect_frames, steps, max_steps)
    obs, steps = yield from _hold(scene, obs, env_i, g_close, 3, frames, collect_frames, steps, max_steps)
    e = np.asarray(scene.annotate(obs, env_i).eef_pose, float)[:3]
    obs, steps = yield from _servo_to(scene, obs, env_i, e + np.array([0.0, 0.0, lift]), g_close, frames,
                                      collect_frames, steps, max_steps, cap=6)
    # release pose: the same success's gripper at its release, relative to its receptacle (both receptacles by
    # their first clean view: they stand still, and the arm hides them later)
    ro = scene.annotate(obs, env_i)
    tgt_live = tgt0 if tgt0 is not None and np.all(np.isfinite(np.asarray(tgt0, float))) else ro.tgt_ground_xy
    plate_m = _first_finite(d["tgt_ground_xy"]) if "tgt_ground_xy" in d else None
    rf = min(max(int(d["release_f"]) if "release_f" in d else len(eef_m) - 1, 0), len(eef_m) - 1)
    rel_xyz = None
    if plate_m is not None and tgt_live is not None and np.all(np.isfinite(np.asarray(tgt_live, float))):
        rel_xyz = eef_xyz_from_dxyz(np.asarray(tgt_live, float), table_z_of(ro),
                                    dxyz_of(eef_m[rf], plate_m, table_z_of(d)),
                                    np.asarray(ro.eef_pose, float)[3:7])
    if rel_xyz is None or not np.all(np.isfinite(rel_xyz)):
        ttrace.update(status="ram_no_release", obs=obs, success=bool(scene.success(env_i)))
        return relobs0, trace, gtrace, ttrace, []
    # carry above the release point first, then down to it
    e = np.asarray(ro.eef_pose, float)[:3]
    over = np.array([rel_xyz[0], rel_xyz[1], max(rel_xyz[2], e[2])])
    obs, steps = yield from _servo_to(scene, obs, env_i, over, g_close, frames, collect_frames, steps, max_steps,
                                      cap=16)
    obs, steps = yield from _servo_to(scene, obs, env_i, rel_xyz, g_close, frames, collect_frames, steps,
                                      max_steps, cap=6)
    obs, steps = yield from _hold(scene, obs, env_i, g_open, 4, frames, collect_frames, steps, max_steps)
    obs, steps = yield from _hold(scene, obs, env_i, g_open, max_steps, frames, collect_frames, steps, max_steps)
    ttrace.update(status="success" if scene.success(env_i) else "ram_done", success=bool(scene.success(env_i)),
                  obs=obs, release_xyz=np.round(rel_xyz, 4).tolist())
    return relobs0, trace, gtrace, ttrace, []


def approach_vla_gen(scene, policy, obs, env_i=0, collect_frames=True, max_steps=64,
                     endpoint_distance=0.04):
    """The frozen policy closes the distance to the object with no memory in the loop. Returns a
    localize-shaped trace, ``reached`` once the gripper is within ``endpoint_distance`` of the object, so the
    interaction stages take over as after a guided localization."""
    frames = [scene.rgb_frame(obs, env_i)] if collect_frames else []
    steps = 0
    relobs = scene.annotate(obs, env_i)
    while steps < max_steps:
        if _horizontal_gap(relobs) <= endpoint_distance:
            break
        chunks = yield Vla(1)
        chunk = np.asarray(chunks[0], np.float32)
        for t in range(len(chunk)):
            obs = yield Step(chunk[t])
            steps += 1
            if collect_frames:
                frames.append(scene.rgb_frame(obs, env_i))
            if scene.success(env_i) or steps >= max_steps:
                break
        relobs = scene.annotate(obs, env_i)

    reached = _horizontal_gap(relobs) <= endpoint_distance
    return {"status": "reached" if reached else "maxsteps", "obs": obs, "target": {},
            "metrics": [], "frames": frames, "vla_approach": True}


# --------------------------------------------------------------------------------------------------
# Memory-selection arms (RAAG_MEM_SELECT): hold perception, stage logic, gating, guidance and execution
# fixed, and change only WHICH stored success the retrieval calls may return.
#
#   proto -- no state-dependent retrieval. Each object gets one fixed prototype trajectory: the medoid of
#            its successful trajectories' localization and placement endpoint relations (an object the bank
#            has never seen: the medoid of the whole bank). Every stage draws its endpoint and memory chunks
#            from it; the frame inside it is still matched to the current state.
#   look  -- one fixed trajectory per episode, chosen by how the object looks: the stored success whose
#            first-frame object crop is nearest the current one in the policy's crop embedding. No relation
#            enters the choice; every stage and retry is locked to it (``lock_once``).
#   fixed -- one trajectory for every episode: the first the episode may use.
#   random -- one trajectory per episode, drawn uniformly (seeded by the episode, so a rerun draws the same).
#   relproto -- one trajectory for every episode: the medoid of the whole bank's endpoint relations (``proto``
#            without the object grouping).
# Every mode chooses among the memories the episode may use at all (the runner may already leave its own
# configuration out: ``allowed_samples`` on the guides when the episode begins).
# --------------------------------------------------------------------------------------------------
_NAMES_CACHE: dict = {}
_PROTO_CACHE: dict = {}
_LOOK_CACHE: dict = {}


def _bank_first_looks(bank):
    """Each stored success's object look at its first frame: row 0 of its ``_emb.npy`` (the policy's crop
    embedding, written by the collector), unit-normalised. A sample without one gets a zero row (never chosen)."""
    key = id(bank)
    if key not in _LOOK_CACHE:
        rows = []
        for p in bank.paths:
            ep = p[:-4] + "_emb.npy"
            rows.append(np.asarray(np.load(ep)[0], np.float32) if os.path.exists(ep) else None)
        dim = next((len(r) for r in rows if r is not None), 0)
        E = np.stack([r if r is not None else np.zeros(dim, np.float32) for r in rows]) if rows \
            else np.zeros((0, dim), np.float32)
        _LOOK_CACHE[key] = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    return _LOOK_CACHE[key]


def look_sample(bank, crop_emb, pool=None):
    """``look`` mode: (sample, cosine) of the stored success whose first-frame object looks most like ``crop_emb``,
    among ``pool`` (None: all)."""
    E = _bank_first_looks(bank)
    q = np.asarray(crop_emb, np.float32).reshape(-1)
    s = E @ (q / (np.linalg.norm(q) + 1e-9))
    if pool is not None:
        s = np.where(np.isin(np.arange(len(s)), sorted(pool)), s, -np.inf)
    j = int(np.argmax(s))
    return j, float(s[j])


def _bank_object_names(bank):
    key = id(bank)
    if key not in _NAMES_CACHE:
        import json
        names = []
        for j in range(len(bank)):
            try:
                with np.load(bank.paths[j], allow_pickle=True) as d:
                    md = json.loads(str(np.asarray(d["metadata"]).item()))
                names.append(md.get("source_obj"))
            except Exception:   # noqa: BLE001 -- a sample without metadata simply joins no object group
                names.append(None)
        _NAMES_CACHE[key] = names
    return _NAMES_CACHE[key]


def _endpoint_vec(idx, j):
    """(d_xyz / s_dxyz, q) of trajectory j's endpoint under index idx, or None if it has none."""
    t = idx.endpoint_of(j)
    if t is None or not np.isfinite(float(t.get("endpoint_dxy", np.inf))):
        return None
    d = np.asarray(t["d_xyz"], float) / np.asarray(idx.s_dxyz, float)
    if not np.all(np.isfinite(d)):
        return None
    return d, np.asarray(t["q"], float)


def prototype_sample(idx, tidx, obj_name, pool=None):
    """The medoid trajectory of ``obj_name`` (see the block comment above; None: of the whole bank) among the
    trajectories in ``pool`` (None: all). Cached per bank, object and pool."""
    from raag.core.geometry import quat_angle
    key = (id(idx.bank), obj_name, None if pool is None else frozenset(pool))
    if key in _PROTO_CACHE:
        return _PROTO_CACHE[key]
    names = _bank_object_names(idx.bank)
    usable = range(len(idx.bank)) if pool is None else sorted(pool)
    group = [j for j in usable if obj_name is not None and names[j] == obj_name]
    scope = "object"
    if not group:
        group, scope = list(usable), "bank"
    feats = {}
    for j in group:
        loc = _endpoint_vec(idx, j)
        tra = _endpoint_vec(tidx, j) if tidx is not None else None
        if loc is None or (tidx is not None and tra is None):
            continue
        feats[j] = (loc, tra)
    if not feats:
        _PROTO_CACHE[key] = (None, scope, 0)
        return _PROTO_CACHE[key]
    js = sorted(feats)
    s_q = float(getattr(idx, "s_q", 0.5)) or 0.5

    def dist(a, b):
        (la, qa), ta = feats[a]
        (lb, qb), tb = feats[b]
        out = float(np.linalg.norm(la - lb)) + quat_angle(qa, qb, gripper_sym=True) / s_q
        if ta is not None and tb is not None:
            out += float(np.linalg.norm(ta[0] - tb[0]))
        return out

    tot = [sum(dist(a, b) for b in js) for a in js]
    best = js[int(np.argmin(tot))]
    _PROTO_CACHE[key] = (int(best), scope, len(js))
    print(f"[mem_select] prototype for {obj_name!r}: sample {best} ({scope} medoid over {len(js)})",
          flush=True)
    return _PROTO_CACHE[key]


def set_allowed(guides, allowed):
    for g in guides:
        if g is not None:
            g.allowed_samples = None if allowed is None else {int(s) for s in allowed}


def begin_episode_selection(mode, scene, guides, idx, tidx, env_i=0):
    """Set the allowed-trajectory set for one episode, within the memories it may use at all (the guides'
    ``allowed_samples`` as the episode begins). Returns the info recorded in the trace."""
    pool = getattr(guides[0], "allowed_samples", None) if guides and guides[0] is not None else None
    usable = list(range(len(idx.bank))) if pool is None else sorted(pool)
    if mode in ("proto", "relproto"):
        obj = None
        if mode == "proto":
            try:
                obj = scene.metadata(env_i).get("source_obj")
            except Exception:   # noqa: BLE001
                obj = None
        sample, scope, n = prototype_sample(idx, tidx, obj, pool)
        set_allowed(guides, None if sample is None else [sample])
        return {"mode": mode, "object": obj, "sample": sample, "scope": scope, "group": n}
    if mode == "fixed":
        set_allowed(guides, usable[:1])
        return {"mode": "fixed", "sample": usable[0] if usable else None}
    if mode == "random":
        import zlib
        key = str(getattr(guides[0], "episode_key", "") if guides and guides[0] is not None else "")
        sample = usable[int(np.random.default_rng(zlib.crc32(key.encode())).integers(len(usable)))]
        set_allowed(guides, [sample])
        print(f"[mem_select] random: env {env_i} episode {key!r} drew sample {sample}", flush=True)
        return {"mode": "random", "sample": sample, "episode_key": key}
    if mode == "look":
        # the localization guide picks the trajectory by look before its first retrieval (it has the frame and
        # the policy's encoder); lock_once then fixes every stage and retry to it
        if guides and guides[0] is not None:
            guides[0]._choose_by_look = True
        return {"mode": "once", "chooser": "look", "sample": None}
    raise ValueError(f"unknown RAAG_MEM_SELECT={mode!r}")


def lock_once(info, guides, stage_trace):
    """``look`` mode (recorded as mode "once"): after the first stage that retrieved, restrict every stage to
    its trajectory."""
    if info is None or info.get("mode") != "once" or info.get("sample") is not None:
        return
    tgt = (stage_trace or {}).get("target") if isinstance(stage_trace, dict) else None
    if isinstance(tgt, dict) and tgt.get("sample") is not None and int(tgt["sample"]) >= 0:
        info["sample"] = int(tgt["sample"])
        set_allowed(guides, [info["sample"]])
        print(f"[mem_select] once: locked to sample {info['sample']} after {stage_trace.get('stage', 'localize')}",
              flush=True)
