"""Localize stage: retrieve the best memory's grasp-alignment relation r* = (d_xyz*, q*)
(LocalizeIndex.retrieve_target), ground it on the current object and drive the gripper toward it.

  e_xyz = the gripper-frame position error to d_xyz* + orient_w * gate * the finger-line angle error (_exyz)

Each round builds candidate chunks, predicts e_xyz after every step of every candidate (SceneAdapter.
predict_chunk_pose), executes the best candidate up to its lowest-e_xyz step and re-plans. Candidates:
  - fusion (fuse_mode, see _fuse_xyz): one policy chunk whose translation is combined with the clipped servo step
    toward the endpoint by the confidence (servo: the servo step alone, no policy forward);
  - fusion off: k_samples policy chunks (rerank) or one REG-guided chunk (guided_decode), each blended as
    confident * mem_chunk + (1 - confident) * policy_chunk when use_gate, plus mem_chunk itself.
  mem_chunk = the matched trajectory's chunk from its frame closest to now, cut at the grasp alignment
  (match_and_chunk); confident = conf_init (retrieval) * conf_cur (frame match), each 1 / (1 + distance).

The stage ends ``reached`` when no candidate lowers e_xyz by stuck_margin (``stuck_far`` instead when that happens
above handoff_ceiling) and ``maxsteps`` when its steps run out."""
from __future__ import annotations

import os

import numpy as np

import raag.core.image as IU
from raag.core.embodiment import profile as _profile
from raag.core.geometry import (
    ang_dist_pi,
    dxyz_of,
    eef_xyz_from_dxyz,
    gripper_table_angle,
    quat_angle,
    rel_orient,
    rotate_quat_world_z,
    table_z_of,
)
from raag.method.gate import (
    cg_mode,
    install_hook,
    policy_risk,
    retrieval_confidence,
)
from raag.method.localize import D_LO, grasp_endpoint, gripper_grasp_dist
from raag.method.lockstep import Step, Vla

# per-axis weights of d_xyz when matching a memory frame to now (the third, approach-axis component halved)
_DXYZ_MATCH_W = np.array([1.0, 1.0, 0.5], float)

# fusion forms (RAAG_FUSE_MODE, else localize.guide.fuse_mode); "" or "off": no fusion (rerank / REG candidates)
_FUSE_MODES = ("linear", "servo", "residual", "project", "switch")


def _fuse_xyz(mode, a, u, w):
    """Combine the policy's chunk translations ``a`` (H x 3) with one servo step ``u`` (3,).

    linear  : convex blend (1 - w) a + w u, (1 - w) a in a's own dtype       (policy blending)
    residual: a + w u, each step's length capped at the larger of |u| and the policy's longest step
    project : a, minimally corrected so that its progress along the endpoint direction is at least
              w |u|; the policy's sideways motion is kept                     (minimal-intervention filter)
    switch  : u on every step if w >= 0.5, else a unchanged                  (switching arbitration)
    """
    u = np.asarray(u, float).reshape(3)
    if mode == "linear":
        return (1.0 - w) * a + w * u[None, :]
    a = np.asarray(a, float)
    if mode == "residual":
        out = a + w * u[None, :]
        cap = max(float(np.linalg.norm(u)), float(np.linalg.norm(a, axis=1).max(initial=0.0)))
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return np.where(n > cap, out * (cap / np.maximum(n, 1e-9)), out)
    if mode == "project":
        un = float(np.linalg.norm(u))
        if un < 1e-9:
            return a
        e = u / un
        short = w * un - a @ e                      # missing progress toward the endpoint, per step
        return a + np.maximum(short, 0.0)[:, None] * e[None, :]
    if mode == "switch":
        return np.repeat(u[None, :], len(a), axis=0) if w >= 0.5 else a
    raise ValueError(f"fuse mode {mode!r}: linear | residual | project | switch")


def match_and_chunk(index, w_pos, w_q, H, sample, relobs, og, *,
                     endpoint_distance=None, retarget_scene=None, env_i=0, dxyz_match_w=_DXYZ_MATCH_W):
    """In trajectory ``sample``, the reference segment's frame whose gripper-frame (d_xyz, q) is closest to now:
    returns (its forward chunk of up to H steps, the frame index, similarity 1 / (1 + distance)).
      endpoint_distance set (localize): the search and the chunk stop at the grasp-alignment frame;
      endpoint_distance None (transport): the whole carry is searched;
      retarget_scene set: the chunk's translation deltas are rotated into the current gripper frame."""
    d = index.bank.load(sample)
    ground, _phi, _bbox, vis, lo, hi = index._traj_ref(d)
    ground_z = table_z_of(d)
    acts = np.asarray(d["actions"], np.float32)
    eef = np.asarray(d["eef_pose"], float)
    hi = min(hi, len(eef), len(ground))
    if endpoint_distance is not None:                        # localize: up to the grasp-alignment frame
        cf = int(d["close_f"])
        seg = np.asarray(gripper_grasp_dist(eef, cf)[lo:hi], float)
        end = lo + ((grasp_endpoint(seg, len(seg), endpoint_distance) + 1)
                    if len(seg) and np.any(seg >= 0) else max(hi - lo, 1))
    else:                                                    # transport: up to the release
        end = hi
    cur = dxyz_of(relobs.eef_pose, og, table_z_of(relobs))
    q_c = np.asarray(relobs.eef_pose, float)[3:7]
    best_i, best_d = lo, float("inf")
    for i in range(lo, min(end, hi)):
        if not (vis[i] and np.all(np.isfinite(ground[i]))):
            continue
        dd = (w_pos * float(np.linalg.norm((dxyz_of(eef[i], ground[i], ground_z) - cur) * dxyz_match_w))
              + w_q * quat_angle(eef[i, 3:7], q_c, gripper_sym=True) / index.s_q)
        if dd < best_d:
            best_d, best_i = dd, i
    hi_slice = min(best_i + H, max(best_i + 1, end)) if endpoint_distance is not None else best_i + H
    chunk = acts[best_i:hi_slice]
    if len(chunk) and retarget_scene is not None:
        chunk = retarget_scene.retarget_chunk(chunk, eef[best_i, 3:7],
                                              np.asarray(relobs.eef_pose, float)[3:7], i=env_i)
    return (chunk if len(chunk) else None), best_i, 1.0 / (1.0 + best_d)


class LocalizeGuide:
    def __init__(self, scene, policy, index, k_samples=6, w_pos=1.0, w_q=0.0, stuck_margin=0.003,
                 use_gate=False, hold_gripper=None, orient_w=0.0, orient_elong_min=0.35,
                 orient_servo_steps=16, orient_tol_deg=12.0, env_i=0,
                 handoff_ceiling=None, mem_h=None, guided_decode=None,
                 stall_rescue=False, fuse_mode=""):
        self.scene = scene
        self.policy = policy
        self.index = index
        self.i = int(env_i)   # this guide's env row in a batched (lock-step) scene; 0 == single-env
        # how the servo step toward the endpoint enters the policy's motion: RAAG_FUSE_MODE, else the config's
        self.fuse_mode = os.environ["RAAG_FUSE_MODE"] if "RAAG_FUSE_MODE" in os.environ else str(fuse_mode or "")
        if self.fuse_mode not in ("", "off", *_FUSE_MODES):
            raise ValueError(f"fuse_mode {self.fuse_mode!r}: one of {_FUSE_MODES}, '' or 'off' (no fusion)")
        # with fusion: a stall above handoff_ceiling first lets the memory's approach chunk compete
        self.stall_rescue = bool(stall_rescue)
        self.k = k_samples   # policy samples per round without fusion or REG (rerank)
        self.w_pos, self.w_q = w_pos, w_q
        self.stuck_margin = stuck_margin   # a candidate must lower e_xyz by this much (m), else the stage has converged
        # converged with e_xyz above this (m): stuck_far, and the pipeline skips grasp and transport; None: no limit
        self.handoff_ceiling = None if handoff_ceiling is None else float(handoff_ceiling)
        # elongated objects: q* yawed to the current object's long axis, the finger-line angle error added to e_xyz
        self.orient_w, self.orient_elong_min = float(orient_w), float(orient_elong_min)
        self.orient_servo_steps = int(orient_servo_steps)     # max wrist-yaw servo steps per alignment
        self.orient_tol = float(np.radians(orient_tol_deg))   # stop yawing once within this of the target angle
        self._orient_gate = 0.0      # set per run by _align_q_star: the elongation weight of the orientation term
        self.use_gate = use_gate     # blend each policy chunk with the memory chunk by the confidence
        # REG {beta, dims}: one policy sample whose action-bin logits are tilted toward the endpoint, beta scaled by
        # the confidence; None: rerank
        self.guided_decode = dict(guided_decode) if guided_decode else None
        self.H = int(mem_h) if mem_h else getattr(policy, "chunk_len", 8)   # steps of a memory chunk
        self.reference = getattr(index, "reference", "obj")   # obj (localize) | tgt (transport)
        # hold_gripper in the open = +1 convention (None: free, +1: open, -1: closed), mapped to the robot's sign
        _r = getattr(scene, "robot", None) or _profile()
        self.hold_gripper = None if hold_gripper is None else float(hold_gripper) * _r.grip_open_cmd

    def _obj_ground(self, relobs):
        """The reference's ground XY: the object's (localize), updated from every frame where it is not occluded,
        else the last clean value; the receptacle's (transport), latched at its first clean view."""
        ref_mask = relobs.tgt_mask if self.reference == "tgt" else relobs.obj_mask
        g = relobs.tgt_ground_xy if self.reference == "tgt" else relobs.obj_ground_xy
        og = np.asarray(g if g is not None else [np.nan, np.nan], float)
        latched = self.reference == "tgt" and self._og_hist is not None
        if np.all(np.isfinite(og)) and not self._occluded(relobs, ref_mask) and not latched:
            self._og_hist = og
        return self._og_hist if self._og_hist is not None else og

    def _occluded(self, relobs, ref_mask):
        """Whether the gripper mask (or, in transport, the held object's) touches the reference mask."""
        if IU.masks_touch(relobs.grip_mask, ref_mask):
            return True
        return self.reference == "tgt" and IU.masks_touch(relobs.obj_mask, ref_mask)

    def _obj_theta(self, relobs):
        """The object's table-plane (theta, elong) from the last frame where the gripper did not touch it."""
        th = getattr(relobs, "obj_table_theta", None)
        el = float(getattr(relobs, "obj_elong", 0.0) or 0.0)
        if th is not None and np.isfinite(th) and not IU.masks_touch(relobs.grip_mask, relobs.obj_mask):
            self._obj_theta_hist = (float(th), el)
        if self._obj_theta_hist is not None:
            return self._obj_theta_hist
        return (float(th) if (th is not None and np.isfinite(th)) else float("nan"), el)

    def _align_q_star(self, q_star, relobs, tgt):
        """Yaw q* about world z by the change of object orientation from the memory's object to the current one,
        when both are elongated (gate = min(elong) >= orient_elong_min). Returns (q_star, gate)."""
        if self.reference != "obj" or self.orient_w <= 0:
            return q_star, 0.0
        cur_th, cur_el = self._obj_theta(relobs)
        mem_th = tgt.get("obj_theta", float("nan"))
        gate = min(cur_el, float(tgt.get("obj_elong", 0.0) or 0.0))
        if gate < self.orient_elong_min or not (np.isfinite(cur_th) and np.isfinite(mem_th)):
            return q_star, 0.0
        dth = (float(cur_th) - float(mem_th) + np.pi / 2.0) % np.pi - np.pi / 2.0   # object-orientation delta
        return rotate_quat_world_z(q_star, dth), gate

    def _exyz(self, eef, og, gz, d_xyz_star, q_star):
        """The localize cost e_xyz = the gripper-frame position error to d_xyz* + orient_w * gate * the finger-line
        angle error to q*. Returns (e_xyz, e_pos, e_ang_rad)."""
        eef = np.asarray(eef, float)
        e_pos = float(np.linalg.norm(dxyz_of(eef, og, gz) - d_xyz_star))
        e_ang = float(ang_dist_pi(gripper_table_angle(eef[3:7]), gripper_table_angle(q_star)))
        return e_pos + self.orient_w * self._orient_gate * e_ang, e_pos, e_ang

    def _yaw_align(self, obs, steps, max_steps, d_xyz_star, q_star, target_finger_angle, extra, trace,
                   collect_frames):
        """Yaw the finger line in place toward ``target_finger_angle`` (table-plane rad), at most orient_servo_steps
        steps, stopping within orient_tol. Generator: yields Step; returns the updated (obs, steps)."""
        for _ in range(self.orient_servo_steps):
            ro = self.scene.annotate(obs, self.i)
            ef = np.asarray(ro.eef_pose, float)
            if steps >= max_steps or ang_dist_pi(gripper_table_angle(ef[3:7]), target_finger_angle) <= self.orient_tol:
                break
            dth = (target_finger_angle - gripper_table_angle(ef[3:7]) + np.pi / 2.0) % np.pi - np.pi / 2.0
            q_step = rotate_quat_world_z(ef[3:7], dth)
            a = np.asarray([self.scene.servo_action(ef[:3], q_step, i=self.i)], np.float32)   # hold xyz, yaw only
            if self.hold_gripper is not None:
                a[:, 6] = self.hold_gripper
            obs = yield Step(a[0])
            steps += 1
            m, _ = self._metric(self.scene.annotate(obs, self.i), steps, d_xyz_star, q_star, extra)
            if collect_frames:
                trace["frames"].append(self.scene.rgb_frame(obs, self.i))
            trace["metrics"].append(m)
        return obs, steps

    def _metric(self, ro, step, d_xyz_star, q_star, extra):
        """The per-step metrics (one per frame) and e_xyz (_exyz). Returns (metric_dict, e_xyz)."""
        og = self._obj_ground(ro)
        ef = np.asarray(ro.eef_pose, float)
        ground_z = table_z_of(ro)
        e_xyz, e_pos, e_ang = self._exyz(ef, og, ground_z, d_xyz_star, q_star)
        eef_star = eef_xyz_from_dxyz(og, ground_z, d_xyz_star, q_star)
        m = {"step": step, "e_xyz": e_xyz, "e_pos": e_pos, "e_orient_deg": float(np.degrees(e_ang)),
             "orient_gate": float(self._orient_gate), "orient_w": float(self.orient_w),
             "e_q": quat_angle(q_star, ef[3:7], gripper_sym=True),
             "e_xy": float(np.linalg.norm(eef_star[:2] - ef[:2])), "e_z": float(abs(eef_star[2] - ef[2])),
             "obj_ground_xy": og.tolist(), "eef_xy": ef[:2].tolist(), "reached": False}
        # diagnostic positions: the goal, the gripper pose and the simulator's object / receptacle
        m["eef_star_xyz"] = np.asarray(eef_star, float).tolist()
        m["eef_xyz"] = ef[:3].tolist()
        m["eef_quat"] = ef[3:7].tolist()
        for _k in ("sim_obj_xyz", "sim_tgt_xyz"):
            _v = getattr(ro, _k, None)
            m[_k] = np.asarray(_v, float)[:3].tolist() if _v is not None else None
        m.update(extra)
        return m, e_xyz

    def run_gen(self, obs, max_steps=64, collect_frames=True):
        """The localize loop as a generator: one ``yield Vla(...)`` per round and ``obs = yield Step(action)`` per
        step, so a driver can batch the policy forward and the simulator step across envs. collect_frames=False
        skips the per-step RGB frames."""
        self._og_hist, self._obj_theta_hist = None, None
        relobs = self.scene.annotate(obs, self.i)
        if getattr(self.index, "key", "relational") == "emb":   # RAAG_LOCALIZE_KEY=emb: retrieve by the crop embedding
            try:
                _crop = self.scene.frame_obs(obs, i=self.i)[1]
                relobs.crop_emb = self.policy.encode_crops(_crop[None])[0]
            except Exception:
                relobs.crop_emb = None
        if getattr(self, "_choose_by_look", False):
            # RAAG_MEM_SELECT=look: the episode's one memory, the allowed one whose first frame looks most alike
            self._choose_by_look = False
            try:
                from raag.comparisons.ablations import look_sample
                _crop = self.scene.frame_obs(obs, i=self.i)[1]
                _j, _s = look_sample(self.index.bank, self.policy.encode_crops(_crop[None])[0],
                                     getattr(self, "allowed_samples", None))
                self.allowed_samples = {int(_j)}
                print(f"[mem_select] look: env {self.i} chose sample {_j} (cosine {_s:.3f})", flush=True)
            except Exception as _e:   # noqa: BLE001 -- the arm then retrieves unrestricted; the log says so
                print(f"[mem_select] look: env {self.i} could not choose ({type(_e).__name__}: {_e})", flush=True)
        # allowed_samples: the trajectories this episode may retrieve (None: all)
        tgt = self.index.retrieve_target(relobs, allowed=getattr(self, "allowed_samples", None))
        trace = {"target": tgt, "frames": [self.scene.rgb_frame(obs, self.i)] if collect_frames else [],
                 "metrics": []}
        self._live_trace = trace   # read by the pipeline's EnvHorizonEnd handler (frames mutate in place)
        ground_cur = self.index._ref_obs(relobs)[0]
        if tgt is None or ground_cur is None or not np.all(np.isfinite(ground_cur)):
            trace["status"] = "no_retrieval"
            trace["obs"] = obs
            _om = getattr(relobs, "obj_mask", None)
            _ox = getattr(relobs, "obj_xyz", None)
            print(f"[no_retrieval] env {self.i}: obj_mask_px={int(np.sum(_om)) if _om is not None else -1} "
                  f"match={'none' if tgt is None else 'ok'} grip_open={float(relobs.grip_open):.3f} "
                  f"eef={np.round(np.asarray(relobs.eef_pose, float)[:3], 3).tolist()} "
                  f"obj_xyz={np.round(np.asarray(_ox, float).reshape(-1)[:3], 3).tolist() if _ox is not None else None}",
                  flush=True)
            return trace
        d_xyz_star = np.asarray(tgt["d_xyz"], float)
        q_star, self._orient_gate = self._align_q_star(np.asarray(tgt["q"], float), relobs, tgt)
        sample = int(tgt["sample"])
        conf_init = 1.0 / (1.0 + float(tgt.get("dist", 0.0)))
        mem_rel = None
        if self.reference == "obj" and self._orient_gate > 0:
            dmem = self.index.bank.load(sample)
            if "obj_table_theta" in dmem:
                me = np.asarray(dmem["eef_pose"], float)
                mo = np.asarray(dmem["obj_table_theta"], float).reshape(-1)
                mem_rel = np.array([rel_orient(me[j, 3:7], mo[j]) if j < len(mo) else np.nan
                                    for j in range(len(me))])
        _NO = {"rank": None, "memsrc": None, "injected": False, "cost": None,
               "conf_init": conf_init, "conf_cur": None, "confident": None}

        m0, e_xyz = self._metric(relobs, 0, d_xyz_star, q_star, dict(_NO))
        trace["metrics"].append(m0)

        steps, reached, stuck_far = 0, False, False
        while steps < max_steps:
            relobs = self.scene.annotate(obs, self.i)
            og = self._obj_ground(relobs)
            cur_theta = self._obj_theta(relobs)[0]
            eef = np.asarray(relobs.eef_pose, float)
            gz = table_z_of(relobs)
            cur_e_xyz = self._exyz(eef, og, gz, d_xyz_star, q_star)[0]
            # the memory chunk from the trajectory's frame closest to now, cut at its grasp-alignment endpoint
            mem_chunk, mem_i, sim = match_and_chunk(
                self.index, self.w_pos, self.w_q, self.H, sample, relobs, og,
                endpoint_distance=getattr(self.index, "endpoint_distance", D_LO), retarget_scene=self.scene,
                env_i=self.i)
            confident = conf_init * sim
            conf = {"conf_init": conf_init, "conf_cur": sim, "confident": confident}
            # fusion: one policy sample (none for servo) combined with the servo step; otherwise rerank or REG
            fuse_mode = self.fuse_mode
            fuse_linear = fuse_mode in _FUSE_MODES
            _cg = cg_mode() if fuse_mode == "linear" else ""   # RAAG_CG: the confidence gate sets the blend weight
            if fuse_linear:
                if _cg:
                    install_hook(self.policy)
                vla_chunks = (yield Vla(1)) if fuse_mode != "servo" else []
            elif self.guided_decode is not None:
                # REG: one sample with the logits tilted toward the clipped servo step to the endpoint, beta times
                # the confidence
                Hc = getattr(self.policy, "chunk_len", 8)
                t_steps = np.full((Hc, 7), np.nan)
                eef_star = np.asarray(eef_xyz_from_dxyz(og, gz, d_xyz_star, q_star), float).reshape(-1)[:3]
                if np.all(np.isfinite(eef_star)):
                    t_steps[:, :3] = np.asarray(self.scene.servo_action(eef_star, None, i=self.i),
                                                float).reshape(-1)[:3]
                beta_eff = float(self.guided_decode.get("beta", 10.0)) * float(confident)
                g = {"t_steps": t_steps, "beta": beta_eff,
                     "dims": self.guided_decode.get("dims", [1, 1, 1, 0, 0, 0, 0])}
                vla_chunks = yield Vla(1, guide=g)
            else:
                vla_chunks = yield Vla(self.k)
            cands = []   # (actions, is_pure_mem)
            if fuse_linear:
                eef_star = np.asarray(eef_xyz_from_dxyz(og, gz, d_xyz_star, q_star), float).reshape(-1)[:3]
                u = (np.asarray(self.scene.servo_action(eef_star, None, i=self.i), float).reshape(-1)[:3]
                     if np.all(np.isfinite(eef_star)) else None)
                w = float(np.clip(confident, 0.0, 1.0))
                if os.environ.get("RAAG_FUSE_W"):   # a fixed blend weight instead of the confidence
                    w = float(np.clip(float(os.environ["RAAG_FUSE_W"]), 0.0, 1.0))
                if _cg:
                    # the confidence gate as the blend weight: w = c_risk * c_ret
                    c_ret = (retrieval_confidence(tgt.get("dist", float("inf")), self.index.calibrate_tau())
                             if _cg in ("joint", "ret") else 1.0)
                    c_risk, d_emb = 1.0, float("nan")
                    if _cg in ("joint", "risk"):
                        z = getattr(self.policy, "_emb_env", {}).get(self.i)
                        if z is None:
                            raise RuntimeError("RAAG_CG: no policy embedding captured for this env")
                        c_risk, d_emb = policy_risk()(z)
                    w = float(np.clip(c_risk * c_ret, 0.0, 1.0))
                    conf.update({"c_risk": float(c_risk), "c_ret": float(c_ret), "d_emb": float(d_emb),
                                 "w_cg": w})
                    if steps % 8 == 0:
                        print(f"[cg] env {self.i} step {steps}: d_emb={d_emb:.2f} c_risk={c_risk:.3f} "
                              f"D={float(tgt.get('dist', float('nan'))):.2f} c_ret={c_ret:.3f} w={w:.3f} "
                              f"(own weight {float(np.clip(confident, 0.0, 1.0)):.3f})", flush=True)
                for v in vla_chunks:
                    v = np.asarray(v, np.float32).copy()
                    if u is not None and np.all(np.isfinite(u)):
                        v[:, :3] = _fuse_xyz(fuse_mode, v[:, :3], u[:3], w).astype(np.float32)
                    cands.append((v, False))
                if fuse_mode == "servo" and u is not None and np.all(np.isfinite(u)):
                    a_srv = np.asarray(self.scene.servo_action(eef_star, None, i=self.i), np.float32).reshape(-1)
                    cands.append((np.tile(a_srv, (int(getattr(self.policy, "chunk_len", 8)), 1)), False))
            else:
                for v in vla_chunks:
                    v = np.asarray(v, np.float32)
                    if self.use_gate and mem_chunk is not None:
                        L = min(len(v), len(mem_chunk))
                        cands.append(((confident * mem_chunk[:L] + (1.0 - confident) * v[:L]).astype(np.float32), False))
                    else:
                        cands.append((v, False))
                if mem_chunk is not None:
                    cands.append((np.asarray(mem_chunk, np.float32), True))
            # the candidate step with the lowest predicted e_xyz
            best_e, best_ci, best_s = cur_e_xyz, -1, -1
            for ci, (traj, _) in enumerate(cands):
                for s in range(len(traj)):
                    pos, quat = self.scene.predict_chunk_pose(traj[:s + 1], self.i)
                    pe = np.concatenate([np.asarray(pos, float).reshape(-1)[:3],
                                         np.asarray(quat, float).reshape(-1)[:4]])
                    e = self._exyz(pe, og, gz, d_xyz_star, q_star)[0]
                    if e < best_e:
                        best_e, best_ci, best_s = e, ci, s
            rescued = False
            if (self.stall_rescue and fuse_linear and mem_chunk is not None
                    and (best_ci < 0 or best_e >= cur_e_xyz - self.stuck_margin)
                    and self.handoff_ceiling is not None and cur_e_xyz > self.handoff_ceiling):
                # stalled above handoff_ceiling: the memory's approach chunk competes before stuck_far
                traj_m = np.asarray(mem_chunk, np.float32)
                for s in range(len(traj_m)):
                    pos, quat = self.scene.predict_chunk_pose(traj_m[:s + 1], self.i)
                    pe = np.concatenate([np.asarray(pos, float).reshape(-1)[:3],
                                         np.asarray(quat, float).reshape(-1)[:4]])
                    e = self._exyz(pe, og, gz, d_xyz_star, q_star)[0]
                    if e < best_e:
                        best_e, best_ci, best_s = e, len(cands), s
                if best_ci == len(cands):
                    cands.append((traj_m, True))
                    rescued = best_e < cur_e_xyz - self.stuck_margin
            # converged: no candidate lowers e_xyz by stuck_margin
            if best_ci < 0 or best_e >= cur_e_xyz - self.stuck_margin:
                if self.handoff_ceiling is not None and cur_e_xyz > self.handoff_ceiling:
                    stuck_far = True
                    break
                reached = True
                if trace["metrics"]:
                    trace["metrics"][-1]["reached"] = True
                break
            traj, is_mem = cands[best_ci]
            # a memory chunk wins (elongated objects): first yaw to the matched memory frame's gripper-object angle
            if is_mem and mem_rel is not None and 0 <= mem_i < len(mem_rel) \
                    and np.isfinite(mem_rel[mem_i]) and np.isfinite(cur_theta):
                obs, steps = yield from self._yaw_align(
                    obs, steps, max_steps, d_xyz_star, q_star, float(cur_theta) + float(mem_rel[mem_i]),
                    {**conf, "rank": -4, "memsrc": [sample, mem_i, 1], "injected": True}, trace, collect_frames)
            # execute the winner up to its lowest-e_xyz step, then re-plan
            chosen = np.asarray(traj, np.float32).copy()
            if self.hold_gripper is not None:
                chosen[:, 6] = self.hold_gripper
            extra = {**conf, "rank": (-1 if is_mem else best_ci), "injected": bool(is_mem), "cost": float(best_e),
                     "memsrc": ([sample, mem_i, len(traj)] if (mem_chunk is not None and (is_mem or self.use_gate))
                                else None)}
            if rescued:
                extra["rescue"] = True
            for c in range(best_s + 1):
                obs = yield Step(chosen[c])
                steps += 1
                if collect_frames:
                    trace["frames"].append(self.scene.rgb_frame(obs, self.i))
                m, e_xyz = self._metric(self.scene.annotate(obs, self.i), steps, d_xyz_star, q_star, extra)
                trace["metrics"].append(m)
                if steps >= max_steps:
                    break
        # converged: a final yaw to the endpoint's finger-line angle (q*)
        if reached and self.orient_w > 0 and self._orient_gate >= self.orient_elong_min:
            obs, steps = yield from self._yaw_align(
                obs, steps, max_steps, d_xyz_star, q_star, gripper_table_angle(q_star),
                {**dict(_NO), "rank": -3}, trace, collect_frames)
            if trace["metrics"]:
                trace["metrics"][-1]["reached"] = True
        trace["status"] = "reached" if reached else ("stuck_far" if stuck_far else "maxsteps")
        trace["obs"] = obs
        return trace
