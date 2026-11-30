"""One LIBERO env per bddl: reseeded placement retries, the official init state without re-pointing the controller,
openpi's observation preprocessing (both pictures turned half round; the 8-d state: eef position, axis-angle, gripper
qpos), and the task's goal predicates for the records."""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from raag import paths
from raag.envs.libero import MUJOCO, runs

LIBERO_ENV_RESOLUTION = 256    # px: the cameras of the official clients' envs
DUMMY_ACTION = [0.0] * 6 + [-1.0]
ENV_SEED = 7                   # env.seed(...), as the official clients call it
PLACEMENT_ATTEMPTS = 12        # reseeded tries of a placement that raises RandomizationError


def check_mujoco() -> None:
    """Refuse a MuJoCo other than MUJOCO (unless RAAG_MUJOCO_ANY=1)."""
    import mujoco

    want = MUJOCO
    if mujoco.__version__ != want and os.environ.get("RAAG_MUJOCO_ANY") != "1":
        try:
            side = paths.path("MUJOCO332_OVERLAY")
        except KeyError:
            side = f"a folder with mujoco=={want}"
        raise RuntimeError(f"MuJoCo {mujoco.__version__} ({mujoco.__file__}); LIBERO runs on {want}: put {side} first "
                           "on PYTHONPATH (RAAG_MUJOCO_ANY=1: run with this one anyway)")


def setup_libero(source: str) -> None:
    """Point ``import libero`` at one LIBERO package - "recovery" (the pinned LIBERO-Recovery copy) or "plus"
    (LIBERO-Plus, whose envs take their assets from its own assets folder) - with a config
    written up front (LIBERO prompts on stdin without one)."""
    assert source in ("recovery", "plus"), f"LIBERO package {source!r}: recovery | plus"
    if source == "plus":
        home = Path(paths.path("LIBERO_PLUS_ROOT"))
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")   # (its init-state files, under torch>=2.6)
    else:
        home = Path(paths.path("LIBERO_RECOVERY_ROOT")) / "LIBERO"
    pkg = home / "libero" / "libero"
    cfg_dir = runs(".libero_config", source)
    cfg = {
        "benchmark_root": str(pkg),
        "bddl_files": str(pkg / "bddl_files"),
        "init_states": str(pkg / "init_files"),
        "datasets": paths.path("LIBERO_DATASETS"),
        "assets": str(pkg / "assets"),
    }
    # (written atomically: many clients start at once and LIBERO re-reads it on every get_libero_path())
    target = cfg_dir / "config.yaml"
    text = yaml.safe_dump(cfg)
    if not target.exists() or target.read_text(encoding="utf-8") != text:
        tmp = cfg_dir / f".config.{os.getpid()}.tmp"
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, target)
    os.environ["LIBERO_CONFIG_PATH"] = str(cfg_dir)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    check_mujoco()                     # (after MUJOCO_GL: mujoco picks its GL backend when it is first imported)
    if str(home) not in sys.path:
        sys.path.insert(0, str(home))


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """robosuite's quat (xyzw) -> axis-angle, exactly as the official clients compute it."""
    quat = np.array(quat, dtype=np.float64)
    quat[3] = min(max(quat[3], -1.0), 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


@dataclass
class PolicyObs:
    """What a LIBERO policy is allowed to see (images already rotated to training convention)."""

    image: np.ndarray        # (256, 256, 3) uint8 agentview
    wrist_image: np.ndarray  # (256, 256, 3) uint8 eye-in-hand
    state: np.ndarray        # (8,) eef pos, axis-angle, gripper qpos
    instruction: str


class LiberoSim:
    """One OffScreenRenderEnv (render=False: physics and predicates only) for one bddl, reused across its init states;
    built after tasks.load_suite has set up the LIBERO package."""

    def __init__(self, bddl_path: str, instruction: str, *, seed_base: int = 0, render: bool = True):
        from libero.libero.envs import OffScreenRenderEnv
        from libero.libero.envs.env_wrapper import ControlEnv
        from robosuite.utils.errors import RandomizationError

        self._rand_err = RandomizationError
        self.bddl_path, self.instruction = str(bddl_path), instruction
        if render:
            env_cls = OffScreenRenderEnv
            env_args = {"bddl_file_name": self.bddl_path, "camera_heights": LIBERO_ENV_RESOLUTION,
                        "camera_widths": LIBERO_ENV_RESOLUTION}
        else:
            env_cls = ControlEnv
            env_args = {"bddl_file_name": self.bddl_path, "has_renderer": False,
                        "has_offscreen_renderer": False, "use_camera_obs": False}
        self.env = None
        for attempt in range(PLACEMENT_ATTEMPTS):
            np.random.seed(seed_base + attempt)
            try:
                self.env = env_cls(**env_args)
                break
            except RandomizationError:
                continue
        if self.env is None:
            raise RuntimeError(f"could not place objects for {bddl_path}")
        self.env.seed(ENV_SEED)

    # ------------------------------------------------------------------ lifecycle
    @property
    def inner(self):
        return self.env.env

    @property
    def robot(self):
        return self.inner.robots[0]

    def reset(self, seed_base: int = 0) -> bool:
        """``env.reset()`` with reseeded retries."""
        for attempt in range(PLACEMENT_ATTEMPTS):
            np.random.seed(seed_base + attempt)
            try:
                self.env.reset()
                return True
            except self._rand_err:
                continue
        return False

    def step(self, action):
        return self.env.step(list(np.asarray(action, dtype=np.float64)))

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:  # noqa: BLE001 - mujoco/EGL teardown noise is harmless
            pass

    # ------------------------------------------------------------------ the hand (forward kinematics)
    def eef_pos(self) -> np.ndarray:
        """The grip site's place (world, m)."""
        return np.array(self.inner.sim.data.site_xpos[self.robot.eef_site_id], dtype=np.float64)

    def eef_rotation(self) -> np.ndarray:
        """The grip site's world rotation (columns: its x, y, z axes; x the fingers' closing axis, z the approach)."""
        return np.array(self.inner.sim.data.site_xmat[self.robot.eef_site_id], dtype=np.float64).reshape(3, 3)

    def finger_gap(self) -> float:
        """The parallel gripper's opening (sum of |finger joint positions|; ~0.08 open, ~0 closed)."""
        q = self.inner.sim.data.qpos
        return float(np.sum(np.abs(q[self.robot._ref_gripper_joint_pos_indexes])))

    # ------------------------------------------------------------------ observations
    def policy_obs(self, obs: dict) -> PolicyObs:
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        state = np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"])).astype(np.float32)
        return PolicyObs(img, wrist, state, self.instruction)

    def goal_progress(self) -> list[bool]:
        """Whether each of the task's goal predicates holds now (simulator truth, for the records)."""
        env = self.inner
        return [bool(env._eval_predicate(st)) for st in env.parsed_problem["goal_state"]]
