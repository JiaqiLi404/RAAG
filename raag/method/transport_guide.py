"""Transport stage: carry the grasped object to the receptacle and release it.

The carry is retrieved on the receptacle (``LocalizeIndex(reference="tgt")``). The gripper, held closed, is servoed
to the matched carry frame's receptacle-relative pose raised by ``replay_z_lift``; the memory's carry actions are then
replayed open-loop and the gripper opens where the memory opened (after a servo to the memory's release pose when
``release_xy_tau`` is set). The object must stay fixed in the gripper frame (``grasp_motion_verified``); otherwise
the gripper opens and the stage returns ``not_grasped``."""
from __future__ import annotations

import dataclasses

import numpy as np

from raag.core.embodiment import grip_is_open, grip_set, open_action
from raag.core.embodiment import profile as _profile
from raag.core.geometry import dxyz_of, eef_xyz_from_dxyz, table_z_of
from raag.method.localize_guide import LocalizeGuide, match_and_chunk
from raag.method.lockstep import Step


def _obj_in_gripper(eef_pose, obj_xyz):
    """The object's 3-D position in the gripper frame (a 3-vector)."""
    o = np.asarray(obj_xyz, float)
    return dxyz_of(eef_pose, o[:2], o[2])


def obj_in_hand(relobs, robot=None) -> bool:
    """Whether the object is between the fingers: within the robot's ``held_obj_max_dist`` of the end-effector frame
    (False when the object is unreadable)."""
    obj = getattr(relobs, "obj_xyz", None)
    if obj is None:
        return False
    d = _obj_in_gripper(relobs.eef_pose, obj)
    r = robot or _profile()
    return bool(float(np.linalg.norm(d)) <= float(getattr(r, "held_obj_max_dist", 0.06)))


def grasp_motion_metrics(eef_start, obj_start, eef_now, obj_now):
    """The object's drift in the gripper frame since the grasp, and the gripper's and object's world motion."""
    rel0 = _obj_in_gripper(eef_start, obj_start)
    rel1 = _obj_in_gripper(eef_now, obj_now)
    return {
        "relative_drift": float(np.linalg.norm(rel1 - rel0)),
        "eef_motion": float(np.linalg.norm(np.asarray(eef_now, float)[:3] - np.asarray(eef_start, float)[:3])),
        "obj_motion": float(np.linalg.norm(np.asarray(obj_now, float)[:3] - np.asarray(obj_start, float)[:3])),
    }


def grasp_motion_verified(metrics, max_relative_drift):
    """Held: the object drifted at most ``max_relative_drift`` in the gripper frame."""
    return bool(metrics["relative_drift"] <= max_relative_drift)


class TransportGuide:
    def __init__(self, scene, policy, tgt_index, max_steps=64, align_eps=0.02, replay_z_lift=0.02,
                 verify_grasp=True, verify_after_steps=6, max_relative_drift=0.02, failed_release_steps=2,
                 settle_steps=10, env_i=0, release_xy_tau=None, release_align_steps=8):
        self.scene, self.policy, self.index = scene, policy, tgt_index
        self.i = int(env_i)   # env row in a batched scene
        # supplies the held receptacle estimate (_obj_ground), the per-step metrics (_metric) and the chunk length H
        self.guide = LocalizeGuide(scene, policy, tgt_index, env_i=env_i)
        self.max_steps = max_steps
        self.align_eps = align_eps            # the align servo stops within this of its target (m)
        self.replay_z_lift = replay_z_lift    # the align target, and so the replayed carry, is raised this much (m)
        self.verify_grasp = verify_grasp
        self.verify_after_steps = verify_after_steps
        self.max_relative_drift = max_relative_drift
        self.failed_release_steps = failed_release_steps
        self.settle_steps = settle_steps      # open-gripper steps held after the release
        # servo to the memory's release pose until within this before opening (m); None: open where the replay opens
        self.release_xy_tau = None if release_xy_tau is None else float(release_xy_tau)
        self.release_align_steps = int(release_align_steps)

    # ---- generators: the batch driver advances them ----
    def _release_failed_grasp_gen(self, obs, trace, steps, d_xyz_star, q_star, collect_frames):
        g = self.guide
        for _ in range(self.failed_release_steps):
            a = open_action(getattr(self.scene, "robot", None))
            obs = yield Step(a)
            steps += 1
            m, _ = g._metric(
                self.scene.annotate(obs, self.i), steps, d_xyz_star, q_star,
                {"rank": None, "memsrc": None, "injected": False, "cost": None, "conf_init": None,
                 "conf_cur": None, "confident": None, "mode": "failed_grasp_release",
                 "grasp_verified": False, "released": True},
            )
            if collect_frames:
                trace["frames"].append(self.scene.rgb_frame(obs, self.i))
            trace["metrics"].append(m)
        return obs, steps

    def _align_replay_gen(self, obs, relobs, trace, sample, d_xyz_star, q_star,
                          eef_start, obj_start, grasp_verified, max_steps, collect_frames,
                          require_grasp_confirm=False):
        g = self.guide
        steps, released, succeeded = 0, False, bool(self.scene.success(self.i))
        grasp_metrics = None
        og = g._obj_ground(relobs)
        gz = table_z_of(relobs)
        q_cur = np.asarray(relobs.eef_pose, float)[3:7]
        # the memory carry frame closest to now and its similarity (position only)
        _, mem_i, sim = match_and_chunk(self.index, 1.0, 0.0, g.H, sample, relobs, og)
        d = self.index.bank.load(sample)
        rf = int(d["release_f"]) if "release_f" in d else int(d["close_f"])
        eef_mem = np.asarray(d["eef_pose"], float)
        tgt_mem = np.asarray(d["tgt_ground_xy"], float)
        acts = np.asarray(d["actions"], np.float32).copy()
        # a memory whose success ended the episode while holding has no gripper-open: open on its last action
        _rb = getattr(self.scene, "robot", None)
        if len(acts) and not grip_is_open(acts[-1], _rb):
            grip_set(acts[-1], True, _rb)
        mem_i = min(int(mem_i), max(len(acts) - 1, 0))
        dxyz_mem = dxyz_of(eef_mem[mem_i], tgt_mem[mem_i], table_z_of(d))
        # the memory's gripper-receptacle relation at its release (the aim of the release alignment)
        rfi = int(d["release_f"]) if "release_f" in d else len(eef_mem) - 1
        rfi = min(max(rfi, mem_i), len(eef_mem) - 1, len(tgt_mem) - 1)
        dxyz_rel = dxyz_of(eef_mem[rfi], tgt_mem[rfi], table_z_of(d))
        if not np.all(np.isfinite(dxyz_rel)):
            dxyz_rel = dxyz_mem
        end = max(min(int(rf), len(acts)), mem_i + 1)
        chunk = acts[mem_i:end]
        if len(chunk):
            chunk = self.scene.retarget_chunk(chunk, eef_mem[mem_i, 3:7], q_cur, i=self.i)
        eef_target = eef_xyz_from_dxyz(og, gz, dxyz_mem, q_cur)
        eef_target[2] += self.replay_z_lift
        extra = {"rank": -5, "memsrc": [sample, int(mem_i), int(len(chunk))], "injected": True, "cost": None,
                 "conf_init": None, "conf_cur": float(sim), "confident": None}
        trace["loops"].append({"step0": 0, "sample": sample, "frame": int(mem_i), "mode": "align_replay",
                               "sim": float(sim), "chunk_len": int(len(chunk)),
                               "eef_target": eef_target.tolist(), "dxyz_mem": dxyz_mem.tolist()})

        def _exec(a, mode, **kv):
            nonlocal obs, steps, grasp_metrics, grasp_verified
            obs = yield Step(np.asarray(a, np.float32))
            steps += 1
            ro = self.scene.annotate(obs, self.i)
            if not grasp_verified and obj_start is not None and ro.obj_xyz is not None:
                grasp_metrics = grasp_motion_metrics(eef_start, obj_start, ro.eef_pose, ro.obj_xyz)
                if steps >= self.verify_after_steps:
                    grasp_verified = grasp_motion_verified(grasp_metrics, self.max_relative_drift)
            m, _ = g._metric(ro, steps, d_xyz_star, q_star, dict(extra, mode=mode, grasp_verified=grasp_verified,
                                                                 grasp_motion=grasp_metrics, **kv))
            if collect_frames:
                trace["frames"].append(self.scene.rgb_frame(obs, self.i))
            trace["metrics"].append(m)
            return ro

        def _failed_grasp():
            nonlocal obs, steps
            if self.verify_grasp and not grasp_verified and steps >= self.verify_after_steps:
                obs, steps = yield from self._release_failed_grasp_gen(obs, trace, steps, d_xyz_star,
                                                                       q_star, collect_frames)
                trace.update(status="not_grasped", success=False, grasp_motion=grasp_metrics, obs=obs)
                return True
            return False

        # align: servo (position only, gripper closed) to the raised carry-start pose
        ro = relobs
        while steps < max_steps:
            if float(np.linalg.norm(np.asarray(ro.eef_pose, float)[:3] - eef_target)) < self.align_eps:
                break
            a = np.asarray(self.scene.servo_action(eef_target, None, i=self.i), np.float32).copy()
            grip_set(a, False, getattr(self.scene, "robot", None))
            ro = yield from _exec(a, "align", released=False)
            if (yield from _failed_grasp()):
                return trace
            if self.scene.success(self.i):
                succeeded = True
                break

        # replay: the memory's carry, open-loop, opening where the memory opened
        release_pending = False
        for c in range(len(chunk)):
            if succeeded or steps >= max_steps:
                break
            a = np.asarray(chunk[c], np.float32).copy()
            robot = getattr(self.scene, "robot", None)
            mem_open = grip_is_open(chunk[c], robot)
            # a release before verify_after_steps is allowed, unless the grasp must be confirmed first (no grasp
            # stage ran)
            if mem_open and (grasp_verified or (steps < self.verify_after_steps and not require_grasp_confirm)):
                if self.release_xy_tau is not None:
                    release_pending = True
                    break
                grip_set(a, True, robot)
                released = True
            else:
                grip_set(a, False, robot)
            ro = yield from _exec(a, "replay", released=released, mem_open=bool(mem_open))
            if not released and (yield from _failed_grasp()):
                return trace
            succeeded = bool(self.scene.success(self.i))
            if released or succeeded:
                break

        # release alignment (release_xy_tau): servo to the memory's release pose at its own height, then open
        if release_pending and not succeeded and steps < max_steps:
            robot = getattr(self.scene, "robot", None)
            for _ in range(self.release_align_steps):
                # the target from the current receptacle estimate and gripper orientation
                og_now = g._obj_ground(ro) if ro is not None else og
                q_now = np.asarray(ro.eef_pose, float)[3:7] if ro is not None else q_cur
                ok_og = og_now is not None and np.all(np.isfinite(np.asarray(og_now, float)))
                rel_target = eef_xyz_from_dxyz(og_now if ok_og else og, gz, dxyz_rel, q_now)
                cur = np.asarray(ro.eef_pose, float)[:3] if ro is not None else eef_target
                if float(np.linalg.norm(np.asarray(rel_target[:2]) - cur[:2])) <= self.release_xy_tau:
                    break
                if steps >= max_steps:
                    break
                a = np.asarray(self.scene.servo_action(rel_target, None, i=self.i), np.float32).copy()
                grip_set(a, False, robot)
                ro = yield from _exec(a, "release_align", released=False)
                if self.scene.success(self.i):
                    succeeded = True
                    break
            if not succeeded and steps < max_steps:
                a = np.zeros(7, np.float32)
                grip_set(a, True, robot)
                ro = yield from _exec(a, "release", released=True, mem_open=True)
                released = True
                succeeded = bool(self.scene.success(self.i))

        # a grasp that had to be confirmed and never was, with nothing released: not grasped
        if require_grasp_confirm and not grasp_verified and not released and not succeeded:
            obs, steps = yield from self._release_failed_grasp_gen(obs, trace, steps, d_xyz_star, q_star,
                                                                   collect_frames)
            trace.update(status="not_grasped", success=False, grasp_motion=grasp_metrics, obs=obs)
            return trace

        # settle: hold open after the release so a landing that completes the task is seen (beyond max_steps)
        if released and not succeeded:
            for _ in range(self.settle_steps):
                if succeeded:
                    break
                a = open_action(getattr(self.scene, "robot", None))
                yield from _exec(a, "settle", released=True)
                succeeded = bool(self.scene.success(self.i))

        trace["status"] = "success" if succeeded else ("released" if released else "maxsteps")
        trace["success"] = succeeded
        trace["obs"] = obs
        return trace

    def run_gen(self, obs, relobs0, max_steps=None, collect_frames=True, require_grasp_confirm=False):
        max_steps = self.max_steps if max_steps is None else max_steps
        g = self.guide
        g._og_hist = None
        relobs = self.scene.annotate(obs, self.i)
        query = dataclasses.replace(relobs, obj_phi=relobs0.obj_phi, obj_bbox=relobs0.obj_bbox)
        _allowed = getattr(self, "allowed_samples", None)   # memory-selection ablations only
        tgt = self.index.retrieve_target(query, allowed=_allowed)
        if _allowed is not None and len(_allowed) <= 8:
            print(f"[mem_select] transport env {self.i} allowed={sorted(_allowed)} "
                  f"used={None if tgt is None else int(tgt['sample'])}", flush=True)
        trace = {"stage": "transport", "target": tgt, "query": query,
                 "frames": [self.scene.rgb_frame(obs, self.i)] if collect_frames else [],
                 "metrics": [], "loops": []}
        self._live_trace = trace   # read by the pipeline's EnvHorizonEnd handler (frames mutate in place)
        if tgt is None:
            trace["status"], trace["obs"] = "no_retrieval", obs
            return trace
        d_xyz_star = np.asarray(tgt["d_xyz"], float)
        q_star = np.asarray(tgt["q"], float)
        sample = int(tgt["sample"])
        conf_init = 1.0 / (1.0 + float(tgt.get("dist", 0.0)))
        _NO = {"rank": None, "memsrc": None, "injected": False, "cost": None,
               "conf_init": conf_init, "conf_cur": None, "confident": None}
        m0, _ = g._metric(relobs, 0, d_xyz_star, q_star, dict(_NO))
        trace["metrics"].append(m0)
        eef_start = np.asarray(relobs.eef_pose, float).copy()
        obj_start = None if relobs.obj_xyz is None else np.asarray(relobs.obj_xyz, float)[:3].copy()
        # an unreadable object skips the check (taken as held), unless the grasp must be confirmed
        grasp_verified = not self.verify_grasp or (obj_start is None and not require_grasp_confirm)
        trace["grasp_verification_available"] = obj_start is not None
        result = yield from self._align_replay_gen(obs, relobs, trace, sample, d_xyz_star, q_star,
                                                   eef_start, obj_start, grasp_verified, max_steps,
                                                   collect_frames, require_grasp_confirm=require_grasp_confirm)
        return result
