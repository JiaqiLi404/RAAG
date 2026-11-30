from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .profile import ARM_JOINT_NAMES


@dataclass
class SO101PoseReader:
    """Read SO-ARM101 encoder positions and compute base-to-tool FK without sending actions."""

    port: str
    urdf_path: str
    robot_id: str = "follower_arm"
    target_frame: str = "gripper_frame_link"
    joint_names: list[str] | None = None
    joint_zero_offsets_deg: list[float] | None = None
    max_relative_target_deg: float | None = 3.0
    motor_models: dict[str, str] | None = None   # None: LeRobot's own, which are all STS3215
    calibration_dir: Path | None = None   # of LeRobot's calibration of the arm; None: LeRobot's own folder

    @classmethod
    def from_config(cls, robot: dict[str, Any], calibration_dir: Path | None = None) -> SO101PoseReader:
        """Reader for a profile config's ``robot`` section; LeRobot's per-step clip is off (callers rate-limit)."""
        return cls(
            calibration_dir=calibration_dir,
            port=str(robot["port"]),
            urdf_path=str(robot["urdf_path"]),
            robot_id=str(robot.get("id", "follower_arm")),
            target_frame=str(robot.get("target_frame", "gripper_frame_link")),
            joint_names=list(robot.get("joint_names", [])) or None,
            joint_zero_offsets_deg=list(robot.get("joint_zero_offsets_deg", [])) or None,
            max_relative_target_deg=None,
            motor_models=robot.get("motor_models"),
        )

    def __post_init__(self) -> None:
        urdf = Path(self.urdf_path)
        if not urdf.is_file():
            # Allow repository-relative configuration paths when commands are invoked from its root.
            urdf = Path.cwd() / urdf
        if not urdf.is_file():
            raise FileNotFoundError(f"URDF not found: {self.urdf_path}")
        self.urdf_path = str(urdf.resolve())
        self.joint_names = self.joint_names or list(ARM_JOINT_NAMES)
        self.joint_zero_offsets_deg = self.joint_zero_offsets_deg or [0.0] * len(self.joint_names)
        if len(self.joint_zero_offsets_deg) != len(self.joint_names):
            raise ValueError("robot.joint_zero_offsets_deg must match robot.joint_names")
        self.joint_zero_offsets_deg = [float(value) for value in self.joint_zero_offsets_deg]
        self._robot = None
        self._kinematics = None

    def connect(self) -> None:
        """Connect to the follower with torque off and load the kinematics."""
        try:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        except ImportError as exc:
            raise ImportError("LeRobot SO101 support is unavailable in the active environment") from exc
        self._robot = SO101Follower(
            SO101FollowerConfig(
                port=self.port,
                id=self.robot_id,
                cameras={},
                max_relative_target=self.max_relative_target_deg,
                use_degrees=True,
                **({} if self.calibration_dir is None else {"calibration_dir": self.calibration_dir}),
            )
        )
        if not self._robot.calibration:
            raise FileNotFoundError(
                f"LeRobot calibration for robot id {self.robot_id!r} was not loaded. "
                "Run lerobot-calibrate first and reuse the same id."
            )
        if self.motor_models:   # LeRobot refuses to connect to a motor of another model than the declared one
            from ..openvla_oft.deploy.robot_io import install_declared_motor_bus

            install_declared_motor_bus(self._robot, self.motor_models)
        # Connect the bus directly: Robot.connect() runs configure(), which re-enables torque on exit.
        self._robot.bus.connect()
        self._robot.bus.disable_torque()
        # LeRobot's Placo kinematics when installed, else the URDF evaluator (FK is all this needs).
        try:
            from lerobot.model.kinematics import RobotKinematics

            self._kinematics = RobotKinematics(self.urdf_path, self.target_frame, self.joint_names)
        except ImportError:
            from ..kinematics import URDFKinematics

            self._kinematics = URDFKinematics(self.urdf_path, self.target_frame, self.joint_names)

    def joint_positions_deg(self) -> np.ndarray:
        if self._robot is None:
            raise RuntimeError("Robot is not connected")
        observation = self._robot.get_observation()
        try:
            return np.asarray([float(observation[f"{name}.pos"]) for name in self.joint_names], dtype=np.float64)
        except KeyError as exc:
            raise KeyError(
                f"Joint {exc} was not reported. Check robot.joint_names against the follower and URDF."
            ) from exc

    def base_to_tool(self) -> np.ndarray:
        return self.forward_kinematics(self.joint_positions_deg())

    def forward_kinematics(self, joints_deg: np.ndarray) -> np.ndarray:
        """Evaluate URDF FK after mapping LeRobot encoder angles to geometric joint angles."""
        if self._kinematics is None:
            raise RuntimeError("Kinematics is not ready")
        model_joints = np.asarray(joints_deg, dtype=np.float64) + np.asarray(
            self.joint_zero_offsets_deg, dtype=np.float64
        )
        return np.asarray(self._kinematics.forward_kinematics(model_joints), dtype=np.float64)

    def disable_torque(self) -> None:
        if self._robot is None:
            raise RuntimeError("Robot is not connected")
        self._robot.bus.disable_torque()

    def disconnect(self) -> None:
        if self._robot is not None:
            self._robot.disconnect()
            self._robot = None
