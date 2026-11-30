"""One RAAG episode: the stage guides built from the retrieval config, then localize -> grasp -> transport
with the grasp-verification retry loop.

``episode_gen`` is a generator: each stage runs as ``yield from stage.run_gen(...)``, so the lock-step
``raag.method.lockstep.BatchDriver`` can batch the policy forward across environments. It returns
``(relobs0, localize trace, grasp trace, transport trace, attempts)``.

Switches read here:
  * RAAG_METHOD=rtcache|vinn|replay_gr|replay_look|ram -- run a baseline (``raag.comparisons.baselines``) or an ablation
    (``raag.comparisons.ablations``) instead of the method, under the same contract; these arms end without the finishing turn;
  * RAAG_SKIP_LOCALIZE=1 -- the frozen policy makes the approach, the interaction stages still retrieve;
  * RAAG_MEM_SELECT -- which stored trajectories the stages may retrieve (``raag.comparisons.ablations``);
  * RAAG_HANDOFF_AFTER_LOCALIZE=1 / RAAG_HANDOFF_CLOSED_START=1 -- after the approach (or from a start with the
    gripper already closed) the frozen policy is handed the task;
  * ``episode.policy_finishes`` (RAAG_POLICY_FINISHES wins) -- once RAAG's routine has ended without the task
    done, the frozen policy acts for the rest of the step budget;
  * ``grasp.executor`` -- ``memory``: the memory-vote grasp makes the contact; ``alternate``: the frozen policy
    makes it on attempts 1 and 3 (the memory grasp taking over when it does not close) and the memory grasp on
    attempt 2; ``auto``: ``alternate`` for a policy whose competence (``grasp.policy_competence``) reaches
    ``grasp.competence_min``, else ``memory``.

Scenes, policies and indices arrive as arguments; this module imports only ``raag``.
"""
from __future__ import annotations

import os

import numpy as np

from raag.core.embodiment import closed_on_nothing, is_grip_closed, open_action
from raag.method.grasp_guide import GraspGuide, policy_grasp_gen
from raag.method.localize_guide import LocalizeGuide
from raag.method.lockstep import EnvHorizonEnd, Step, Vla
from raag.method.transport_guide import TransportGuide, obj_in_hand

_CONTACT_SAID: set = set()   # (policy name, executor) pairs already logged by grasp.executor auto


def _open_gripper_gen(scene, obs, steps=4):
    """Open the gripper in place for a few steps (no arm motion)."""
    a = open_action(getattr(scene, "robot", None))
    for _ in range(int(steps)):
        obs = yield Step(a)
    return obs


def policy_finishes(cfg):
    """Whether the frozen policy gets the rest of the episode once RAAG's routine has ended without the task
    done (``episode.policy_finishes`` in the retrieval config; RAAG_POLICY_FINISHES wins)."""
    ep = (cfg.get("episode") if hasattr(cfg, "get") else None) or {}
    value = os.environ.get("RAAG_POLICY_FINISHES")
    if value is None:
        return bool(ep.get("policy_finishes", False))
    return value not in ("0", "false", "False")


def policy_alone_gen(scene, live, env_i=0, collect_frames=True, max_steps=None):
    """The frozen policy alone, chunk by chunk, until the environment reports success (returns True), ``live``
    reaches ``max_steps`` steps (returns False) or the driver ends the episode (EnvHorizonEnd). ``live`` (steps,
    obs, frames) is updated in place."""
    while max_steps is None or live["steps"] < max_steps:
        chunks = yield Vla(1)
        for a in np.asarray(chunks[0], np.float32):
            obs = yield Step(a)
            live["steps"] += 1
            live["obs"] = obs
            if collect_frames:
                live["frames"].append(scene.rgb_frame(obs, env_i))
            if scene.success(env_i):
                return True
            if max_steps is not None and live["steps"] >= max_steps:
                return False
    return False


def index_kwargs(cfg):
    return {
        "weights": dict(cfg["weights"]),
        "N": int(cfg["footprint_size"]),
        "endpoint_distance": float(cfg["endpoint_distance"]),
        "s_q": float(cfg["quaternion_scale"]),
        "s_iou": float(cfg["iou_scale"]),
    }


def grasp_index_kwargs(cfg):
    return {
        "h_plan": int(cfg["h_plan"]),
        "w_emb": float(cfg["w_emb"]),
        "w_pose": float(cfg["w_pose"]),
        "w_height": float(cfg["w_height"]),
        "w_rel": float(cfg["w_rel"]),
        "endpoint_distance": float(cfg["endpoint_distance"]),
        "s_q": float(cfg["quaternion_scale"]),
        "default_s_rel": float(cfg["default_relative_scale"]),
        "delta_dims": int(cfg["delta_dims"]),
    }


def scene_kwargs(cfg):
    """The annotation and control knobs of the config that a SceneAdapter takes. ``table_z`` and ``crop_box``
    are not among them: each scene calibrates its own table height and crop size."""
    a = (cfg or {}).get("annotation", {}) or {}
    keys = ("orient_n_px_span", "servo_max_step", "servo_max_rot",
            "off_table_margin", "failure_appearance_quat_tau", "failure_adjacent_gap_tau")
    return {k: a[k] for k in keys if k in a}


def make_guides(scene, policy, idx, gidx, tidx, cfg, env_i=0):
    lcfg = cfg["localize"]["guide"]
    guide = LocalizeGuide(
        scene,
        policy,
        idx,
        k_samples=int(lcfg["k_samples"]),
        w_pos=float(lcfg["w_pos"]),
        w_q=float(lcfg["w_q"]),
        stuck_margin=float(lcfg["stuck_margin"]),
        use_gate=bool(lcfg["use_gate"]),
        hold_gripper=lcfg["hold_gripper"],
        orient_w=float(lcfg.get("orient_w", 0.0)),
        orient_elong_min=float(lcfg.get("orient_elong_min", 0.35)),
        orient_servo_steps=int(lcfg.get("orient_servo_steps", 16)),
        orient_tol_deg=float(lcfg.get("orient_tol_deg", 12.0)),
        handoff_ceiling=lcfg.get("handoff_ceiling"),
        mem_h=lcfg.get("mem_h"),
        guided_decode=lcfg.get("guided_decode"),
        stall_rescue=bool(lcfg.get("stall_rescue", False)),
        fuse_mode=lcfg.get("fuse_mode"),
        env_i=env_i,
    )
    gguide = (GraspGuide(scene, policy, gidx, **dict(cfg["grasp"]["guide"]), env_i=env_i)
              if gidx is not None else None)
    if tidx is None:
        return guide, gguide, None
    tcfg = cfg["transport"]
    verify = tcfg["grasp_verification"]
    tguide = TransportGuide(
        scene,
        policy,
        tidx,
        **dict(tcfg["guide"]),
        verify_grasp=bool(verify["enabled"]),
        verify_after_steps=int(verify["verify_after_steps"]),
        max_relative_drift=float(verify["max_relative_drift"]),
        failed_release_steps=int(verify["failed_release_steps"]),
        env_i=env_i,
    )
    return guide, gguide, tguide


def _method_arm(mode, scene, guide, tguide, obs, env_i, collect_frames):
    """The generator of a RAAG_METHOD arm, a baseline or an ablation that replaces the pipeline; None: the method."""
    if mode == "rtcache":        # baseline: policy-free retrieve-and-replay over the same bank
        from raag.comparisons.baselines import rtcache_gen
        return rtcache_gen(scene, obs, env_i=env_i, collect_frames=collect_frames)
    if mode == "vinn":           # baseline: distance-weighted k-NN over the same bank, one action per query
        from raag.comparisons.baselines import vinn_gen
        return vinn_gen(scene, obs, env_i=env_i, collect_frames=collect_frames)
    if mode == "ram":            # ablation: visual servoing, RAM-style affordance transfer with no policy action
        from raag.comparisons.ablations import ram_gen
        return ram_gen(scene, guide, obs, env_i=env_i, collect_frames=collect_frames)
    if mode == "replay_look":    # ablation: no geometry, the memory that looks most alike replayed open-loop
        from raag.comparisons.ablations import replay_look_gen
        return replay_look_gen(scene, guide.policy, guide.index, obs, env_i=env_i, collect_frames=collect_frames,
                               allowed=getattr(guide, "allowed_samples", None))
    if mode == "replay_gr":      # ablation: our retrieval, the matched memory's own actions replayed
        from raag.comparisons.ablations import replay_gr_gen
        return replay_gr_gen(scene, guide.policy, guide.index, obs, env_i=env_i, collect_frames=collect_frames,
                             tindex=getattr(tguide, "index", None), allowed=getattr(guide, "allowed_samples", None),
                             tallowed=getattr(tguide, "allowed_samples", None))
    return None


def _contact_executor(cfg, guide, gguide):
    """grasp.executor resolved to memory | alternate; with auto, a memory executor also stops the grasp's
    displacement watch (the memory grasp makes every contact)."""
    executor = str(cfg["grasp"].get("executor", "memory"))
    if executor == "auto":
        name = getattr(guide.policy, "name", "")
        comp = float((cfg["grasp"].get("policy_competence") or {}).get(name, 0.0))
        executor = "alternate" if comp >= float(cfg["grasp"].get("competence_min", 0.5)) else "memory"
        if (name, executor) not in _CONTACT_SAID:   # logged once per process
            _CONTACT_SAID.add((name, executor))
            print(f"[contact] policy {name!r}: competence prior {comp:.3f} -> grasp.executor {executor}", flush=True)
        if executor == "memory" and gguide is not None:
            gguide.moved_check = False
    assert executor in ("memory", "alternate"), f"grasp.executor {executor!r}: memory | alternate | auto"
    return executor


def _start_gen(scene, obs, env_i):
    """The episode's start: (obs, relobs0, closed, reopened). A gripper closed at the start counts as holding (with
    the robot's start_closed_needs_object, only with the object in the hand); fingers shut on nothing are opened."""
    relobs0 = scene.annotate(obs, env_i)
    robot = getattr(scene, "robot", None)
    closed = is_grip_closed(relobs0.grip_open, robot)
    if closed and getattr(robot, "start_closed_needs_object", False):
        closed = obj_in_hand(relobs0, robot)
    if closed and closed_on_nothing(relobs0.grip_open, robot):
        obs = yield from _open_gripper_gen(scene, obs)
        return obs, scene.annotate(obs, env_i), False, True
    return obs, relobs0, closed, False


def _grasp_gen(scene, guide, gguide, obs, policy_turn, max_steps, env_i, collect_frames):
    """The grasp from the localize endpoint: the memory-vote grasp, or on the policy's turn the frozen policy, the
    memory grasp taking over when it does not close."""
    if not policy_turn:
        return (yield from gguide.run_gen(obs, max_steps=max_steps, collect_frames=collect_frames))
    first = yield from policy_grasp_gen(scene, guide.policy, gguide.index, obs, env_i=env_i, max_steps=max_steps,
                                        moved_check=gguide.moved_check, collect_frames=collect_frames, live=gguide)
    if first["status"] != "maxsteps":
        return first
    gtrace = yield from gguide.run_gen(first["obs"], max_steps=max_steps, collect_frames=collect_frames)
    gtrace["frames"] = first["frames"] + gtrace["frames"]
    gtrace["policy_steps"] = len(first["metrics"]) - 1
    return gtrace


def _handoff_gen(scene, obs, env_i, collect_frames, attempt):
    """The frozen policy is handed the task (at most 96 steps); returns a transport-shaped trace."""
    live = {"steps": 0, "obs": obs, "frames": []}
    ok = yield from policy_alone_gen(scene, live, env_i=env_i, collect_frames=collect_frames, max_steps=96)
    return {"status": "handoff" if ok else "handoff_maxsteps", "success": ok, "steps": live["steps"],
            "obs": live["obs"], "metrics": [], "frames": live["frames"], "loops": [], "attempt": attempt}


def _not_grasped(obs, attempt, **why):
    """The transport trace of an attempt that ends before the carry (``why``: moved / empty_close)."""
    return {"stage": "transport", "status": "not_grasped", "success": False, **why, "obs": obs, "metrics": [],
            "frames": [], "loops": [], "attempt": attempt}


def _finish_trace(trace, gtrace, ttrace, obs, attempt):
    """The finishing turn's trace, from the last stage trace's observation."""
    last = next((t for t in (ttrace, gtrace, trace) if isinstance(t, dict) and t.get("obs") is not None), None)
    return {"stage": "finish", "status": "policy_horizon", "success": False, "steps": 0,
            "after": next((t.get("status") for t in (ttrace, gtrace, trace) if isinstance(t, dict)), None),
            "obs": last["obs"] if last is not None else obs, "target": None, "metrics": [],
            "frames": [], "loops": [], "attempt": attempt}


def _live_trace(g):
    t = getattr(g, "_live_trace", None) if g is not None else None
    return t if isinstance(t, dict) else None


def episode_gen(scene, guide, gguide, tguide, cfg, obs, env_i=0, collect_frames=True):
    """One episode as a generator for the BatchDriver; see the module docstring."""
    arm = _method_arm(os.environ.get("RAAG_METHOD"), scene, guide, tguide, obs, env_i, collect_frames)
    if arm is not None:
        return (yield from arm)

    handoff = os.environ.get("RAAG_HANDOFF_AFTER_LOCALIZE") == "1"
    handoff_closed = os.environ.get("RAAG_HANDOFF_CLOSED_START") == "1"
    skip_localize = os.environ.get("RAAG_SKIP_LOCALIZE") == "1"
    max_attempts = max(1, int(cfg["transport"]["grasp_verification"]["max_attempts"]))
    localize_steps = int(cfg["localize"]["guide"]["max_steps"])
    grasp_steps = int(cfg["grasp"]["guide"]["max_steps"])
    executor = _contact_executor(cfg, guide, gguide)
    attempts = []
    sel_info, sel_guides = None, (guide, gguide, tguide)
    if os.environ.get("RAAG_MEM_SELECT"):
        from raag.comparisons.ablations import begin_episode_selection, lock_once
        sel_info = begin_episode_selection(os.environ["RAAG_MEM_SELECT"], scene, sel_guides,
                                           guide.index, getattr(tguide, "index", None), env_i)
    obs, relobs0, closed, reopened_at_start = yield from _start_gen(scene, obs, env_i)
    start_closed = bool(tguide is not None and closed)
    robot = getattr(scene, "robot", None)

    trace = gtrace = ttrace = finish = None
    stage = "localize"       # the stage in flight, whose live trace the budget handler keeps
    try:
        for attempt in range(1, max_attempts + 1):
            relobs0 = scene.annotate(obs, env_i)
            why = "grasp verification failed; reopening and "
            if attempt == 1 and start_closed:
                # a closed start: no approach and no grasp (empty traces keep the records uniform); transport first,
                # its grasp check falling back to localize if nothing is held
                trace = {"status": "grip_closed_skip", "obs": obs, "target": {}, "metrics": [], "frames": [],
                         "attempt": attempt}
                gtrace = {"status": "closed", "obs": obs, "metrics": [], "frames": [], "attempt": attempt}
                stage = "transport"
                if handoff_closed:
                    ttrace = yield from _handoff_gen(scene, obs, env_i, collect_frames, attempt)
                    attempts.append({"localize": trace, "grasp": gtrace, "transport": ttrace})
                    break
                ttrace = yield from tguide.run_gen(obs, relobs0, collect_frames=collect_frames,
                                                   require_grasp_confirm=True)
                if sel_info is not None:
                    lock_once(sel_info, sel_guides, ttrace)
            else:
                stage = "localize"
                if skip_localize:
                    from raag.comparisons.ablations import approach_vla_gen
                    trace = yield from approach_vla_gen(
                        scene, guide.policy, obs, env_i=env_i, collect_frames=collect_frames, max_steps=localize_steps,
                        endpoint_distance=float(cfg["localize"]["index"]["endpoint_distance"]))
                else:
                    trace = yield from guide.run_gen(obs, max_steps=localize_steps, collect_frames=collect_frames)
                trace["attempt"] = attempt
                if sel_info is not None:
                    lock_once(sel_info, sel_guides, trace)
                    trace["mem_select"] = dict(sel_info)
                if handoff:
                    stage, gtrace = "transport", None
                    ttrace = yield from _handoff_gen(scene, trace.get("obs", obs), env_i, collect_frames, attempt)
                    attempts.append({"localize": trace, "grasp": None, "transport": ttrace})
                    break
                gtrace = None
                if gguide is not None and trace["status"] == "reached":
                    stage = "grasp"
                    gtrace = yield from _grasp_gen(scene, guide, gguide, trace.get("obs", obs),
                                                   executor == "alternate" and attempt % 2 == 1, grasp_steps,
                                                   env_i, collect_frames)
                    gtrace["attempt"] = attempt
                    if reopened_at_start and attempt == 1:
                        gtrace["reopened_at_start"] = True
                ttrace = None
                gobs = gtrace.get("obs", obs) if gtrace is not None else obs
                if gtrace is not None and gtrace.get("status") == "moved":
                    # the object was displaced on the way: RAAG approaches it again where it is now
                    if is_grip_closed(scene.annotate(gobs, env_i).grip_open, robot):
                        gobs = yield from _open_gripper_gen(scene, gobs)
                    ttrace = _not_grasped(gobs, attempt, moved=True)
                    why = f"object displaced during the grasp ({gtrace.get('moved_by', 0) * 100:.1f} cm); "
                elif tguide is not None and gtrace is not None and gtrace.get("status") == "closed":
                    if closed_on_nothing(scene.annotate(gobs, env_i).grip_open, robot):
                        # the fingers closed on nothing: reopen and approach again, no empty carry
                        reopened = yield from _open_gripper_gen(scene, gobs)
                        gtrace["status"] = "empty_close"
                        ttrace = _not_grasped(reopened, attempt, empty_close=True)
                        why = "empty close (finger joints); reopening and "
                    else:
                        stage = "transport"
                        ttrace = yield from tguide.run_gen(gobs, relobs0, collect_frames=collect_frames)
            if ttrace is not None:
                ttrace["attempt"] = attempt
            attempts.append({"localize": trace, "grasp": gtrace, "transport": ttrace})
            if ttrace is None or ttrace.get("status") != "not_grasped" or attempt >= max_attempts:
                break
            obs = ttrace["obs"]
            print(f"[retry] {why}restarting localize ({attempt + 1}/{max_attempts}) [env {env_i}]", flush=True)
        if policy_finishes(cfg) and not (ttrace or {}).get("success"):
            # RAAG's routine ended without the task done: the frozen policy acts for the rest of the budget (the
            # environment's success only ends the episode, as for the frozen arm)
            finish = _finish_trace(trace, gtrace, ttrace, obs, len(attempts) + 1)
            attempts.append({"localize": {"status": "finish", "frames": [], "metrics": [], "target": {},
                                          "attempt": finish["attempt"]},
                             "grasp": None, "transport": finish})
            stage = "finish"
            if (yield from policy_alone_gen(scene, finish, env_i=env_i, collect_frames=collect_frames)):
                finish.update(status="policy_success", success=True)
            ttrace = finish
    except EnvHorizonEnd:
        # the step budget (or a hard horizon) ended the episode mid-stage: the environment's verdict on the last
        # step decides success; the stage in flight keeps its live trace
        succ = bool(scene.success(env_i))
        if stage == "finish":
            finish.update(success=succ, status="policy_success" if succ else "policy_horizon")
            print(f"[pipeline] env {env_i}: budget ended while the policy finished (after "
                  f"{finish['after']}, {finish['steps']} steps) -> success={succ}", flush=True)
            return relobs0, trace, gtrace, finish, attempts
        if stage == "localize":
            trace = _live_trace(guide) or trace
        elif stage == "grasp":
            gtrace = _live_trace(gguide) or gtrace
        elif stage == "transport":
            ttrace = _live_trace(tguide) or ttrace
        for t in (trace, gtrace, ttrace):
            if isinstance(t, dict) and "status" not in t:
                t["status"] = "horizon"
        if not isinstance(trace, dict):
            trace = {"status": "horizon", "obs": obs, "target": {}, "metrics": [], "frames": []}
        if not isinstance(ttrace, dict):
            ttrace = {"stage": "transport", "status": "horizon", "obs": obs, "target": {},
                      "metrics": [], "frames": [], "loops": []}
        ttrace["success"] = succ
        ttrace["attempt"] = len(attempts) + 1
        attempts.append({"localize": trace, "grasp": gtrace, "transport": ttrace})
        print(f"[pipeline] env {env_i}: episode horizon hit mid-{stage} -> success={succ}", flush=True)
    return relobs0, trace, gtrace, ttrace, attempts
