"""Robot and action-space facts -- the one place RAAG reads them from: the action layout (gripper channel and
sign), the gripper's symmetry and finger axis, its proprioceptive width scale and the table height.

A SceneAdapter declares ``robot`` (a RobotProfile) and calls ``set_profile(self.robot)`` in ``make()``. Pure
geometry helpers read the active profile via ``profile()`` (one process drives one kind of environment); code with
a scene handle uses ``scene.robot``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RobotProfile:
    name: str = "widowx"
    action_dim: int = 7
    grip_idx: int = 6                 # gripper channel in the env-ready action
    grip_open_cmd: float = 1.0        # action value that commands OPEN (hold/neutral action)
    close_settle_steps: int = 0       # steps the grasp holds the gripper closed before transport starts

    # ---- proprioceptive gripper scale (per robot) ----------------------------------------------------
    grip_open_full: float = 0.074      # grip_open when fully open
    grip_closed_empty: float = 0.030   # grip_open after closing on nothing
    grip_closed_thr: float = 0.05      # below this the gripper counts as closed / possibly holding
    # a start with the gripper closed also needs the object between the fingers (the width alone cannot tell)
    start_closed_needs_object: bool = False
    held_obj_max_dist: float = 0.06    # largest distance of a held object from the reported end-effector frame
    # 180-deg flip about the approach axis (wxyz) folding the two physically equal finger orders
    flip_quat: tuple = (0.0, 1.0, 0.0, 0.0)
    # axis (gripper-local) the two fingers open/close along — defines the table-plane grasp line
    finger_axis: tuple = (0.0, 1.0, 0.0)
    # table height for memory samples that do not record one (the bridge table)
    table_z_default: float = 0.86

    # gripper command levels of a gripper channel that is an absolute finger position; None: +-grip_open_cmd
    grip_open_level: float | None = None
    grip_close_level: float | None = None

    # physical-grasp test (raag.memory.phases.physical_grasp): the drop from open, and the width after the close,
    # as ratios to the open width
    grasp_drop_min: float = 0.15
    grasp_post_ratio_min: float = 0.10

    def flip_quat_np(self) -> np.ndarray:
        return np.asarray(self.flip_quat, float)

    def finger_axis_np(self) -> np.ndarray:
        return np.asarray(self.finger_axis, float)

    def hold_action(self) -> np.ndarray:
        """Neutral action for finished/padding envs: zero motion, gripper held open."""
        a = np.zeros(self.action_dim, np.float32)
        a[self.grip_idx] = self.grip_open_cmd
        return a


# ManiSkill PutOnPlate25 and the SIMPLER bridge tasks: the same WidowX250S and 7-dof base-frame delta-EEF actions.
WIDOWX = RobotProfile()

# robosuite Franka OSC_POSE (LIBERO): world-frame deltas, gripper +1 closes; the finger width is |q0| + |q1|.
FRANKA_OSC = RobotProfile(
    name="franka_osc", grip_open_cmd=-1.0, close_settle_steps=14,
    grip_open_full=0.081, grip_closed_empty=0.002, grip_closed_thr=0.06,
    start_closed_needs_object=True, held_obj_max_dist=0.10,
)

# SO-ARM101: 6-dof absolute joint targets in degrees, channel 5 = the gripper position (larger = more open);
# grip_closed_thr is only read on an episode's first frame. gripper_frame_link is a fingertip TCP.
SO101 = RobotProfile(
    name="so101", action_dim=6, grip_idx=5, close_settle_steps=8,
    grip_open_full=47.0, grip_closed_empty=1.38, grip_closed_thr=10.0,
    grip_open_level=45.0, grip_close_level=1.0,
    grasp_post_ratio_min=0.035,
    start_closed_needs_object=True, held_obj_max_dist=0.06,
    # the two-finger symmetry axis: gripper_frame_link's local -Z
    flip_quat=(0.0, 0.0, 0.0, 1.0),
)

_ACTIVE: RobotProfile = WIDOWX


def set_profile(p: RobotProfile) -> None:
    global _ACTIVE
    _ACTIVE = p


def profile() -> RobotProfile:
    return _ACTIVE


# ---- gripper-channel helpers: the only way algorithm code touches the gripper action channel ----
def grip_set(a, open_: bool, robot: RobotProfile | None = None):
    """Set the gripper channel of env-ready action ``a`` to OPEN (True) or CLOSE (False), in place."""
    r = robot or _ACTIVE
    if r.grip_open_level is not None:
        a[r.grip_idx] = r.grip_open_level if open_ else r.grip_close_level
        return a
    a[r.grip_idx] = r.grip_open_cmd if open_ else -r.grip_open_cmd
    return a


def grip_is_open(action, robot: RobotProfile | None = None) -> bool:
    """Whether one env-ready action commands the gripper OPEN (robot sign convention applied)."""
    r = robot or _ACTIVE
    if r.grip_open_level is not None:
        midpoint = 0.5 * (float(r.grip_open_level) + float(r.grip_close_level))
        return float(action[r.grip_idx]) > midpoint
    return float(action[r.grip_idx]) * r.grip_open_cmd > 0.0


def is_grip_closed(grip_open, robot: RobotProfile | None = None) -> bool:
    """Whether the measured width is low enough that the gripper may be closed / holding something."""
    r = robot or _ACTIVE
    return float(grip_open) < float(r.grip_closed_thr)


def closed_on_nothing(grip_open, robot: RobotProfile | None = None, frac: float = 0.25) -> bool:
    """Fingers shut on nothing, read from the finger joints alone: within ``frac`` of the way from the robot's
    empty-closed width to its closed threshold."""
    r = robot or _ACTIVE
    lo, hi = float(r.grip_closed_empty), float(r.grip_closed_thr)
    return float(grip_open) <= lo + frac * (hi - lo)


def open_action(robot: RobotProfile | None = None) -> np.ndarray:
    """Zero-motion action with the gripper commanded OPEN (alias of RobotProfile.hold_action)."""
    return (robot or _ACTIVE).hold_action()
