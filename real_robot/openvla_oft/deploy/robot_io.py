"""The SO101 follower's frozen calibration and motor bus as the deployment uses them."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ...so101 import JOINT_NAMES, REPO_ROOT

CALIBRATION_DATA = REPO_ROOT / "real_robot/outputs/calibration_data"

# MotorCalibration fields that define the joint frame of the recorded degrees.
CALIBRATION_FIELDS = ("id", "drive_mode", "homing_offset", "range_min", "range_max")
# Those of them that every motor keeps itself, where LeRobot's calibration has written them.
REGISTER_FIELDS = ("homing_offset", "range_min", "range_max")
STEPS_PER_TURN = 4096
# Attempts at reading them all (LeRobot reads every register once, and a packet may be lost).
REGISTER_READ_ATTEMPTS = 5
# Retries for the torque writes LeRobot sends with ``num_retry=0``.
TORQUE_WRITE_RETRIES = 5


class _ReliableTorqueWritesMixin:
    """Torque enable/disable with at least TORQUE_WRITE_RETRIES retries."""

    def disable_torque(self, motors=None, num_retry: int = 0) -> None:
        super().disable_torque(
            motors, num_retry=max(int(num_retry), TORQUE_WRITE_RETRIES)
        )

    def enable_torque(self, motors=None, num_retry: int = 0) -> None:
        super().enable_torque(
            motors, num_retry=max(int(num_retry), TORQUE_WRITE_RETRIES)
        )


def active_calibration_dir() -> Path:
    """The ``motor/`` calibration directory of the profile ACTIVE_PROFILE names (LeRobot's layout)."""
    pointer = CALIBRATION_DATA / "ACTIVE_PROFILE"
    if not pointer.is_file():
        raise FileNotFoundError(f"Missing calibration profile pointer: {pointer}")
    relative = pointer.read_text(encoding="utf-8").strip()
    if not relative:
        raise ValueError(f"{pointer} is empty")
    return (CALIBRATION_DATA / relative / "motor").resolve()


def frozen_calibration(calibration_dir: Path, robot_id: str) -> dict[str, dict[str, int]]:
    """Load the calibration that was in force when the demonstrations were recorded."""
    path = calibration_dir / f"{robot_id}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"No frozen calibration at {path}. The policy outputs absolute joint targets in "
            "the degree frame of the arm it was trained on; running against a different "
            "calibration silently shifts every joint."
        )
    calibration = json.loads(path.read_text(encoding="utf-8"))
    missing = [name for name in JOINT_NAMES if name not in calibration]
    if missing:
        raise ValueError(f"{path} has no calibration of {', '.join(missing)}")
    return calibration


class WrongMotorCalibration(RuntimeError):
    """The motors hold another calibration than the one everything is computed with."""


def calibration_mismatches(
    loaded: dict[str, Any], frozen: dict[str, Any], fields: Sequence[str] = CALIBRATION_FIELDS
) -> list[str]:
    """Compare a calibration, as LeRobot loaded it or as the motors hold it, with the frozen one, field by field."""

    def value(entry: Any, field: str) -> int:
        return int(entry[field] if isinstance(entry, dict) else getattr(entry, field))

    problems = []
    for motor in sorted(frozen):
        if motor not in loaded:
            problems.append(f"{motor}: missing")
            continue
        for field in fields:
            got, want = value(loaded[motor], field), value(frozen[motor], field)
            if got != want:
                off = f" ({abs(got - want) * 360.0 / STEPS_PER_TURN:.1f} degrees)" if field == "homing_offset" else ""
                problems.append(f"{motor}.{field}: {got} instead of {want}{off}")
    return problems


def calibration_in_motors(bus: Any) -> dict[str, Any]:
    """The calibration that the motors hold, read from them."""
    for _ in range(REGISTER_READ_ATTEMPTS - 1):
        try:
            return bus.read_calibration()
        except ConnectionError:   # a packet was lost
            time.sleep(0.05)
    return bus.read_calibration()


def other_arm(found: dict[str, Any], motor_dir: Path, robot_id: str) -> str | None:
    """The other arm of the profile whose calibration the motors hold, if they do."""
    for path in sorted(motor_dir.glob("*.json")):
        if path.stem == robot_id:
            continue
        try:
            if not calibration_mismatches(found, frozen_calibration(motor_dir, path.stem), REGISTER_FIELDS):
                return path.stem
        except (KeyError, TypeError, ValueError):   # not the calibration of an arm
            continue
    return None


def restore_command(bus: Any, motor_dir: Path, arm: str) -> str:
    """The command that writes the profile's calibration back into the motors, with what it needs to know of this arm."""
    sts3250 = [name for name, motor in bus.motors.items() if getattr(motor, "model", None) == "sts3250"]
    return (f"python -m real_robot.scripts.arm_motors restore --name {motor_dir.parent.name} --port {bus.port}"
            + (" --arm leader" if arm == "leader" else "") + (f" --sts3250 {' '.join(sts3250)}" if sts3250 else ""))


def require_profile_in_motors(bus: Any, motor_dir: Path, robot_id: str, arm: str = "follower") -> None:
    """Refuse an arm whose motors hold another calibration than the profile has for it; nothing is written.

    Its angles would be off, and with them the policy's targets and RAAG's geometry, and nothing else would tell.
    """
    found = calibration_in_motors(bus)
    problems = calibration_mismatches(found, frozen_calibration(motor_dir, robot_id), REGISTER_FIELDS)
    if not problems:
        return
    other = other_arm(found, motor_dir, robot_id)
    if other is not None:
        raise WrongMotorCalibration(f"The arm on {bus.port} is {other}, not {robot_id}: the two ports are swapped.")
    raise WrongMotorCalibration(
        f"The motors of {robot_id} do not hold the calibration of {motor_dir.parent.name}, so its angles would be off:\n- "
        + "\n- ".join(problems)
        + "\nIf the arm was only calibrated again, this writes the old values back into them:\n"
        f"  {restore_command(bus, motor_dir, arm)}\n"
        "If a servo was changed or its horn came off, calibrate anew (docs/REAL_ROBOT.md, 3.5)."
    )


def goals_at_the_present_pose(bus: Any) -> None:
    """Make the goal registers, which still hold the last command, the present pose: LeRobot's ``configure()`` leaves the
    motors on, and they would go there."""
    bus.sync_write("Goal_Position", bus.sync_read("Present_Position"))


def install_declared_motor_bus(robot: Any, motor_models: dict[str, str]) -> None:
    """Install a Feetech bus with the declared motor models (LeRobot assumes all STS3215)."""
    from lerobot.motors import Motor, MotorNormMode  # noqa: PLC0415
    from lerobot.motors.feetech import FeetechMotorsBus  # noqa: PLC0415

    class ReliableFeetechMotorsBus(_ReliableTorqueWritesMixin, FeetechMotorsBus):
        """Feetech bus with retries for configuration-time torque transitions."""

    body_mode = MotorNormMode.DEGREES if robot.config.use_degrees else MotorNormMode.RANGE_M100_100
    motors = {
        name: Motor(
            index,
            motor_models[name],
            MotorNormMode.RANGE_0_100 if name == "gripper" else body_mode,
        )
        for index, name in enumerate(JOINT_NAMES, start=1)
    }
    robot.bus = ReliableFeetechMotorsBus(
        port=robot.config.port,
        motors=motors,
        calibration=robot.calibration,
    )
