"""Grasp stage: a closed loop from the localize hand-off until the gripper closes.

Each round:
  1. encode the current masked object+gripper crop (as the collector did) -> emb_cur
  2. GraspIndex.match_topk(emb_cur, eef_pose, obj_ground) -> the k most similar memories' grasp chunks
  3. the policy samples vla_samples chunks; the vla_keep most mutually consistent join the pool
  4. aggregate_plan soft-votes the pool into one h_exec-step chunk, which is executed
until the gripper closes or max_steps. Each round's retrieval (topk) and kept plans are recorded for the video.
``policy_grasp_gen`` is the alternative where the frozen policy makes the contact."""
from __future__ import annotations

import numpy as np

import raag.core.image as IU
from raag.method.grasp import GraspIndex, aggregate_plan, select_vla
from raag.method.lockstep import Encode, Step, Vla


def _open_g(scene):
    """The gripper-open command value of the scene's robot (channel 6; +1 when it cannot be read)."""
    try:
        return float(np.asarray(scene.robot.hold_action(), float).reshape(-1)[6])
    except Exception:
        return 1.0


def clean_object_xy(relobs):
    """The object's ground estimate when this frame sees it clean (the gripper mask does not touch it), else None."""
    og = relobs.obj_ground_xy
    if og is None:
        return None
    og = np.asarray(og, float)
    if not np.all(np.isfinite(og)) or IU.masks_touch(relobs.grip_mask, relobs.obj_mask):
        return None
    return og


class MovedWatch:
    """Whether the object was displaced since the stage began: a clean ground estimate farther than twice the bank's
    still-object drift (``GraspIndex.still_drift``) from the first one."""

    def __init__(self, still_drift):
        self.limit = None if still_drift is None else 2.0 * float(still_drift)
        self.start = None
        self.moved_by = 0.0

    def update(self, relobs):
        og = clean_object_xy(relobs)
        if self.limit is None or og is None:
            return False
        if self.start is None:
            self.start = og
            return False
        self.moved_by = float(np.linalg.norm(og - self.start))
        return self.moved_by > self.limit


def _sim_diag(ro):
    """Diagnostic positions for the per-step metrics: the gripper's and the simulator's object (when exposed)."""
    out = {"eef_xyz": [float(v) for v in np.asarray(ro.eef_pose, float)[:3]]}
    sim = getattr(ro, "sim_obj_xyz", None)
    if sim is not None:
        out["sim_obj_xyz"] = [float(v) for v in np.asarray(sim, float).reshape(-1)[:3]]
    return out


class GraspGuide:
    def __init__(self, scene, policy, grasp_index: GraspIndex, k=5, w_emb=1.0, w_pose=0.25, w_rel=0.1,
                 w_height=0.25, h_exec=2, keep=2, consensus_tau_scale=1.0, vla_samples=4, vla_keep=2,
                 max_steps=24, env_i=0, grip_verify_margin=None, moved_check=False):
        self.scene = scene
        self.policy = policy
        self.index = grasp_index
        self.i = int(env_i)   # env row in a batched (lock-step) scene; 0 == single-env
        self.k = k
        self.w_emb, self.w_pose, self.w_rel, self.w_height = w_emb, w_pose, w_rel, w_height
        self.h_exec = h_exec
        self.keep = keep
        self.consensus_tau_scale = consensus_tau_scale   # width scale of the vote's consensus kernel
        self.vla_samples = vla_samples   # policy chunks sampled per round
        self.vla_keep = vla_keep         # ... of which the most mutually consistent join the vote
        self.max_steps = max_steps
        # after a close, a grip_open this far (m) below the matched memory's post-close grip means an empty close:
        # reopen and continue; None: off
        self.grip_verify_margin = None if grip_verify_margin is None else float(grip_verify_margin)
        # stop without closing once the object has been displaced (MovedWatch); the pipeline approaches it again
        self.moved_check = bool(moved_check)
        self._grip_retries = 0
        self._og = None

    def _obj_ground(self, relobs):
        """The object's ground estimate, updated only from frames where the gripper mask does not touch the
        object mask (else the last clean value)."""
        og = relobs.obj_ground_xy
        og = np.asarray(og, float) if og is not None else np.array([np.nan, np.nan])
        if np.all(np.isfinite(og)) and not IU.masks_touch(relobs.grip_mask, relobs.obj_mask):
            self._og = og
        return self._og if self._og is not None else og

    def _close_settle(self, obs, trace, steps, max_steps, loop, closed, collect_frames):
        """Hold position with the gripper closed for the robot's ``close_settle_steps`` so the fingers shut
        before transport. Generator: yields Step; returns (obs, steps)."""
        n = int(getattr(getattr(self.scene, "robot", None), "close_settle_steps", 0) or 0)
        if not (closed and n) or steps >= max_steps or self.scene.success(self.i):
            return obs, steps
        hold = np.zeros(7, np.float32)
        hold[6] = -_open_g(self.scene)
        for _ in range(n):
            obs = yield Step(hold)
            steps += 1
            ro = self.scene.annotate(obs, self.i)
            if collect_frames:
                trace["frames"].append(self.scene.rgb_frame(obs, self.i))
            trace["metrics"].append({"step": steps, "loop": loop, "eef_z": float(ro.eef_pose[2]), **_sim_diag(ro),
                                     "grip_open": float(ro.grip_open), "close_cmd": True, "settle": True})
            if steps >= max_steps or self.scene.success(self.i):
                break
        return obs, steps

    def run_gen(self, obs, max_steps=None, collect_frames=True):
        """The grasp loop as a generator (``yield Encode(crop)``, ``yield Vla(k)``, ``obs = yield Step(a)``), so a
        driver can batch the encode, the policy forward and the simulator step across envs."""
        max_steps = self.max_steps if max_steps is None else max_steps
        self._og = None
        relobs = self.scene.annotate(obs, self.i)
        self._obj_ground(relobs)
        trace = {"stage": "grasp", "frames": [self.scene.rgb_frame(obs, self.i)] if collect_frames else [],
                 "metrics": [], "loops": [], "eef0": np.asarray(relobs.eef_pose, float).tolist()}
        self._live_trace = trace   # read by the pipeline's EnvHorizonEnd handler (frames mutate in place)
        trace["metrics"].append({"step": 0, "loop": 0, "eef_z": float(relobs.eef_pose[2]), **_sim_diag(relobs),
                                 "grip_open": float(relobs.grip_open), "close_cmd": False})
        steps, closed, moved = 0, False, False
        watch = MovedWatch(getattr(self.index, "still_drift", None)) if self.moved_check else None
        if watch is not None:
            watch.update(relobs)
        while steps < max_steps and not closed and not moved:
            relobs = self.scene.annotate(obs, self.i)
            og = self._obj_ground(relobs)
            _, cr = self.scene.frame_obs(obs, i=self.i)
            emb_cur = yield Encode(cr)
            _allowed = getattr(self, "allowed_samples", None)   # memory-selection ablations only
            topk = self.index.match_topk(emb_cur, relobs.eef_pose, og, self.k,
                                         self.w_emb, self.w_pose, self.w_height, self.w_rel, allowed=_allowed)
            if _allowed is not None and len(_allowed) <= 8 and not trace["loops"]:   # audit trail
                print(f"[mem_select] grasp env {self.i} allowed={sorted(_allowed)} "
                      f"used={[int(t['sample']) for t in topk]}", flush=True)
            # vla_samples 0: the vote is over memory chunks only (no action from the policy at all)
            vla_cands = (yield Vla(self.vla_samples)) if self.vla_samples > 0 else []
            vla_sel = (select_vla(vla_cands, self.vla_keep, h_exec=self.h_exec,
                                  delta_dims=getattr(self.index, "delta_dims", 5)) if vla_cands else [])
            plans = [t["chunk"] for t in topk] + vla_sel
            vla_idx = list(range(len(topk), len(plans)))
            avg, close_now, dbg, kept_idx = aggregate_plan(
                plans, self.policy.is_close_cmd,
                scores=[t["score"] for t in topk], vla_idx=vla_idx,
                s_ref=getattr(self.index, "s_ref", None), h_exec=self.h_exec, keep=self.keep,
                delta_dims=getattr(self.index, "delta_dims", 5), consensus_tau_scale=self.consensus_tau_scale)
            kept_src = []
            for ki in kept_idx:
                if ki < len(topk):
                    kept_src.append({"src": "mem", "sample": topk[ki]["sample"], "frame": topk[ki]["frame"]})
                else:
                    kept_src.append({"src": "vla"})
            li = len(trace["loops"])
            trace["loops"].append({
                "step0": steps,
                "topk": [{kk: t[kk] for kk in ("sample", "frame", "score", "sim_emb", "sim_pose", "sim_height", "sim_rel")}
                         for t in topk],
                "agg": dbg, "kept": kept_src, "close_now": bool(close_now),
            })
            if avg is None:
                break
            for a in avg:
                obs = yield Step(a)
                steps += 1
                ro = self.scene.annotate(obs, self.i)
                if collect_frames:
                    trace["frames"].append(self.scene.rgb_frame(obs, self.i))
                trace["metrics"].append({"step": steps, "loop": li, "eef_z": float(ro.eef_pose[2]), **_sim_diag(ro),
                                         "grip_open": float(ro.grip_open),
                                         "close_cmd": bool(self.policy.is_close_cmd(a))})
                if watch is not None and watch.update(ro):
                    moved = True
                    break
                if self.policy.is_close_cmd(a):
                    closed = True
                if closed or self.scene.success(self.i) or steps >= max_steps:
                    break
            if moved:
                break
            # hold the gripper closed for the robot's close_settle_steps
            obs, steps = yield from self._close_settle(obs, trace, steps, max_steps, li, closed, collect_frames)
            # grip check (grip_verify_margin): after the fingers settle, a grip_open below the top memory's post-close
            # grip by more than the margin is an empty close: reopen and continue the stage
            if closed and self.grip_verify_margin is not None and steps < max_steps \
                    and not self.scene.success(self.i) and topk:
                n_settled = int(getattr(getattr(self.scene, "robot", None), "close_settle_steps", 0) or 0)
                n_s = max(1, n_settled)   # the memory's grip is read from n_s frames after its close
                close_g = -_open_g(self.scene)
                hold = np.zeros(int(getattr(self.scene, "action_dim", 7)), np.float32)
                hold[6] = close_g
                ro = self.scene.annotate(obs, self.i)
                # hold closed up to 2 steps in all, counting the settle above
                for _ in range(max(0, 2 - n_settled)):
                    obs = yield Step(hold)
                    steps += 1
                    ro = self.scene.annotate(obs, self.i)
                    if collect_frames:
                        trace["frames"].append(self.scene.rgb_frame(obs, self.i))
                    trace["metrics"].append({"step": steps, "loop": li, "eef_z": float(ro.eef_pose[2]), **_sim_diag(ro),
                                             "grip_open": float(ro.grip_open), "close_cmd": True})
                mem = self.index.bank.load(int(topk[0]["sample"]))
                mg = np.asarray(mem["grip_open"], float)
                cf = int(mem["close_f"])
                expected = float(np.min(mg[cf + n_s:cf + n_s + 4])) if cf + n_s < len(mg) else float("nan")
                got = float(ro.grip_open)
                if np.isfinite(expected) and got < expected - self.grip_verify_margin:
                    self._grip_retries += 1
                    print(f"[grasp] grip verify FAILED (grip={got:.3f} < mem {expected:.3f} - "
                          f"{self.grip_verify_margin:.3f}) -> reopen, retry {self._grip_retries} [env {self.i}]",
                          flush=True)
                    reopen = np.zeros(int(getattr(self.scene, "action_dim", 7)), np.float32)
                    reopen[6] = _open_g(self.scene)
                    for _ in range(max(2, n_s)):
                        obs = yield Step(reopen)
                        steps += 1
                        ro = self.scene.annotate(obs, self.i)
                        if collect_frames:
                            trace["frames"].append(self.scene.rgb_frame(obs, self.i))
                        trace["metrics"].append({"step": steps, "loop": li, "eef_z": float(ro.eef_pose[2]), **_sim_diag(ro),
                                                 "grip_open": float(ro.grip_open), "close_cmd": False})
                    closed = False
        trace["status"] = ("moved" if moved else "closed" if closed
                           else "success" if self.scene.success(self.i) else "maxsteps")
        if watch is not None:
            trace["moved_by"] = round(watch.moved_by, 4)
        trace["obs"] = obs
        return trace


def policy_grasp_gen(scene, policy, index, obs, *, env_i=0, max_steps=24, moved_check=False, collect_frames=True,
                     live=None):
    """The frozen policy makes the contact from RAAG's pre-grasp pose: its chunks run until one commands a close, and
    that chunk runs to its end. Status ``closed``, ``moved`` (the object was displaced before the close),
    ``success`` or ``maxsteps`` (no close; the memory grasp takes over). ``live`` (the memory grasp guide) gets the
    trace as its ``_live_trace`` for the pipeline's budget handler."""
    relobs = scene.annotate(obs, env_i)
    watch = MovedWatch(getattr(index, "still_drift", None)) if moved_check else None
    if watch is not None:
        watch.update(relobs)
    trace = {"stage": "grasp", "executor": "policy", "frames": [scene.rgb_frame(obs, env_i)] if collect_frames else [],
             "metrics": [], "loops": [], "eef0": np.asarray(relobs.eef_pose, float).tolist()}
    if live is not None:
        live._live_trace = trace
    trace["metrics"].append({"step": 0, "loop": 0, "eef_z": float(relobs.eef_pose[2]), **_sim_diag(relobs),
                             "grip_open": float(relobs.grip_open), "close_cmd": False})
    robot = getattr(scene, "robot", None)
    close_g = -_open_g(scene)

    steps, closed, moved = 0, False, False
    while steps < max_steps and not closed and not moved and not scene.success(env_i):
        chunks = yield Vla(1)
        li = len(trace["loops"])
        trace["loops"].append({"step0": steps, "kept": [{"src": "vla"}]})
        for a in np.asarray(chunks[0], np.float32):
            obs = yield Step(a)
            steps += 1
            ro = scene.annotate(obs, env_i)
            if collect_frames:
                trace["frames"].append(scene.rgb_frame(obs, env_i))
            trace["metrics"].append({"step": steps, "loop": li, "eef_z": float(ro.eef_pose[2]), **_sim_diag(ro),
                                     "grip_open": float(ro.grip_open), "close_cmd": bool(policy.is_close_cmd(a))})
            if not closed and watch is not None and watch.update(ro):
                moved = True
                break
            closed = closed or bool(policy.is_close_cmd(a))
            if scene.success(env_i) or (not closed and steps >= max_steps):
                break
    if closed:
        hold = np.zeros(int(getattr(scene, "action_dim", 7)), np.float32)
        hold[int(getattr(robot, "grip_idx", 6))] = close_g
        for _ in range(int(getattr(robot, "close_settle_steps", 0) or 0)):
            obs = yield Step(hold)
            steps += 1
            if collect_frames:
                trace["frames"].append(scene.rgb_frame(obs, env_i))
    trace["status"] = "moved" if moved else "closed" if closed else "success" if scene.success(env_i) else "maxsteps"
    if watch is not None:
        trace["moved_by"] = round(watch.moved_by, 4)
    trace["obs"] = obs
    return trace
