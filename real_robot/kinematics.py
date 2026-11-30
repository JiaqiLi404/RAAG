"""SO-ARM101 kinematics: URDF forward kinematics, damped-least-squares IK and the robot wrapper."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .calibration.transforms import make_transform


def quat_wxyz(rotation: np.ndarray) -> np.ndarray:
    """Rotation matrix -> (w, x, y, z), the order `RelationalObs.eef_pose` uses."""
    trace = float(np.trace(rotation))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        return np.array(
            [
                0.25 * s,
                (rotation[2, 1] - rotation[1, 2]) / s,
                (rotation[0, 2] - rotation[2, 0]) / s,
                (rotation[1, 0] - rotation[0, 1]) / s,
            ],
            dtype=np.float32,
        )
    i = int(np.argmax(np.diag(rotation)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(rotation[i, i] - rotation[j, j] - rotation[k, k] + 1.0) * 2.0
    vector = np.zeros(3)
    vector[i] = 0.25 * s
    vector[j] = (rotation[j, i] + rotation[i, j]) / s
    vector[k] = (rotation[k, i] + rotation[i, k]) / s
    return np.array(
        [(rotation[k, j] - rotation[j, k]) / s, *vector], dtype=np.float32
    )


# ---- URDF forward kinematics ---------------------------------------------------------------- #


def _vector(text: str | None, default: tuple[float, float, float]) -> np.ndarray:
    if not text:
        return np.asarray(default, dtype=np.float64)
    value = np.fromstring(text, sep=" ", dtype=np.float64)
    if value.shape != (3,):
        raise ValueError(f"Expected three values, got {text!r}")
    return value


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = rpy
    cx, sx = np.cos(roll), np.sin(roll)
    cy, sy = np.cos(pitch), np.sin(pitch)
    cz, sz = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def _rotations(vectors: np.ndarray) -> np.ndarray:
    """``cv2.Rodrigues`` of every row, in OpenCV's order of operations, so that the last bits agree too."""
    theta = np.sqrt(vectors[:, 0] * vectors[:, 0] + vectors[:, 1] * vectors[:, 1] + vectors[:, 2] * vectors[:, 2])
    still = theta < np.finfo(np.float64).eps
    x, y, z = (vectors * np.where(still, 0.0, 1.0 / np.where(still, 1.0, theta))[:, None]).T
    cosine = np.array([math.cos(angle) for angle in theta])   # numpy's own differ from the C library's in the last bit
    sine = np.array([math.sin(angle) for angle in theta])
    zero = np.zeros_like(x)
    outer = np.stack([x * x, x * y, x * z, x * y, y * y, y * z, x * z, y * z, z * z], axis=1).reshape(-1, 3, 3)
    cross = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=1).reshape(-1, 3, 3)
    rotations = (cosine[:, None, None] * np.eye(3) + (1.0 - cosine)[:, None, None] * outer
                 + sine[:, None, None] * cross)
    rotations[still] = np.eye(3)
    return rotations


@dataclass(frozen=True)
class _Joint:
    name: str
    kind: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    lower_deg: float | None
    upper_deg: float | None


class URDFKinematics:
    """Forward kinematics of a fixed-base serial URDF chain, joints in degrees (no Placo needed)."""

    def __init__(
        self,
        urdf_path: str | Path,
        target_frame_name: str,
        joint_names: list[str],
        base_frame_name: str = "base_link",
    ) -> None:
        self.urdf_path = Path(urdf_path)
        self.target_frame_name = target_frame_name
        self.base_frame_name = base_frame_name
        self.joint_names = list(joint_names)
        self._joint_index = {name: index for index, name in enumerate(self.joint_names)}
        self._chain = self._load_chain()

        movable = [joint.name for joint in self._chain if joint.kind in {"revolute", "continuous", "prismatic"}]
        missing = [name for name in movable if name not in self._joint_index]
        if missing:
            raise ValueError(f"URDF chain joints missing from robot.joint_names: {missing}")

    def _load_chain(self) -> list[_Joint]:
        root = ET.parse(self.urdf_path).getroot()
        by_child: dict[str, _Joint] = {}
        for element in root.findall("joint"):
            parent_element = element.find("parent")
            child_element = element.find("child")
            if parent_element is None or child_element is None:
                continue
            origin_element = element.find("origin")
            xyz = _vector(None if origin_element is None else origin_element.get("xyz"), (0.0, 0.0, 0.0))
            rpy = _vector(None if origin_element is None else origin_element.get("rpy"), (0.0, 0.0, 0.0))
            axis_element = element.find("axis")
            axis = _vector(None if axis_element is None else axis_element.get("xyz"), (1.0, 0.0, 0.0))
            norm = float(np.linalg.norm(axis))
            if norm:
                axis /= norm
            kind = str(element.get("type", "fixed"))
            limit_element = element.find("limit")
            lower_deg = None
            upper_deg = None
            if kind == "revolute" and limit_element is not None:
                if limit_element.get("lower") is not None:
                    lower_deg = float(np.rad2deg(float(limit_element.get("lower"))))
                if limit_element.get("upper") is not None:
                    upper_deg = float(np.rad2deg(float(limit_element.get("upper"))))
            joint = _Joint(
                name=str(element.get("name")),
                kind=kind,
                parent=str(parent_element.get("link")),
                child=str(child_element.get("link")),
                origin=make_transform(_rpy_matrix(rpy), xyz),
                axis=axis,
                lower_deg=lower_deg,
                upper_deg=upper_deg,
            )
            by_child[joint.child] = joint

        chain: list[_Joint] = []
        current = self.target_frame_name
        visited: set[str] = set()
        while current != self.base_frame_name:
            if current in visited:
                raise ValueError(f"Cycle found while resolving URDF frame {current}")
            visited.add(current)
            try:
                joint = by_child[current]
            except KeyError as exc:
                raise ValueError(
                    f"No URDF chain from {self.base_frame_name!r} to {self.target_frame_name!r}; stopped at {current!r}"
                ) from exc
            chain.append(joint)
            current = joint.parent
        return list(reversed(chain))

    def joint_limits_deg(self) -> tuple[np.ndarray, np.ndarray]:
        """Return URDF limits in ``joint_names`` order, using infinities when unspecified."""
        lower = np.full(len(self.joint_names), -np.inf, dtype=np.float64)
        upper = np.full(len(self.joint_names), np.inf, dtype=np.float64)
        for joint in self._chain:
            if joint.name not in self._joint_index:
                continue
            index = self._joint_index[joint.name]
            if joint.lower_deg is not None:
                lower[index] = joint.lower_deg
            if joint.upper_deg is not None:
                upper[index] = joint.upper_deg
        return lower, upper

    def forward_kinematics(self, joint_pos_deg: np.ndarray) -> np.ndarray:
        positions = np.asarray(joint_pos_deg, dtype=np.float64).reshape(-1)
        if len(positions) < len(self.joint_names):
            raise ValueError(f"Expected {len(self.joint_names)} joints, received {len(positions)}")
        transform = np.eye(4, dtype=np.float64)
        for joint in self._chain:
            transform = transform @ joint.origin
            if joint.kind in {"revolute", "continuous"}:
                angle = np.deg2rad(positions[self._joint_index[joint.name]])
                rotation, _ = cv2.Rodrigues(joint.axis * angle)
                transform = transform @ make_transform(rotation, np.zeros(3))
            elif joint.kind == "prismatic":
                distance = positions[self._joint_index[joint.name]]
                transform = transform @ make_transform(np.eye(3), joint.axis * distance)
            elif joint.kind != "fixed":
                raise NotImplementedError(f"Unsupported URDF joint type: {joint.kind}")
        return transform

    def forward_kinematics_batch(self, joint_pos_deg: np.ndarray) -> np.ndarray:
        """``forward_kinematics`` of every row, ``(N, 4, 4)``: the same numbers, one array operation per joint."""
        positions = np.asarray(joint_pos_deg, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] < len(self.joint_names):
            raise ValueError(f"Expected (N, {len(self.joint_names)}) joints, received {positions.shape}")
        transforms = np.tile(np.eye(4), (len(positions), 1, 1))
        for joint in self._chain:
            transforms = transforms @ joint.origin
            if joint.kind in {"revolute", "continuous"}:
                angles = np.deg2rad(positions[:, self._joint_index[joint.name]])
                step = np.tile(np.eye(4), (len(positions), 1, 1))
                step[:, :3, :3] = _rotations(joint.axis[None, :] * angles[:, None])
                transforms = transforms @ step
            elif joint.kind == "prismatic":
                step = np.tile(np.eye(4), (len(positions), 1, 1))
                step[:, :3, 3] = joint.axis[None, :] * positions[:, self._joint_index[joint.name], None]
                transforms = transforms @ step
            elif joint.kind != "fixed":
                raise NotImplementedError(f"Unsupported URDF joint type: {joint.kind}")
        return transforms


# ---- inverse kinematics --------------------------------------------------------------------- #


def rotation_error_vector(current_rotation: np.ndarray, target_rotation: np.ndarray) -> np.ndarray:
    """Return the base-frame rotation vector taking ``current`` to ``target``."""
    delta = np.asarray(target_rotation, dtype=np.float64) @ np.asarray(
        current_rotation, dtype=np.float64
    ).T
    rotvec, _ = cv2.Rodrigues(delta)
    return rotvec.reshape(3)


@dataclass(frozen=True)
class IKResult:
    joints_deg: np.ndarray
    converged: bool
    iterations: int
    position_error_m: float
    rotation_error_deg: float


def solve_damped_least_squares_ik(
    kinematics,
    initial_joints_deg: np.ndarray,
    target_base_tool: np.ndarray,
    *,
    lower_limits_deg: np.ndarray | None = None,
    upper_limits_deg: np.ndarray | None = None,
    position_tolerance_m: float = 0.0015,
    rotation_tolerance_deg: float = 3.0,
    orientation_weight_m_per_rad: float = 0.04,
    damping: float = 0.03,
    finite_difference_deg: float = 0.2,
    max_iteration_step_deg: float = 3.0,
    max_iterations: int = 160,
) -> IKResult:
    """Numerical IK for the five-axis SO101: position first, orientation as a soft objective."""
    target = np.asarray(target_base_tool, dtype=np.float64)
    if target.shape != (4, 4):
        raise ValueError("target_base_tool must be a 4x4 homogeneous transform")
    joints = np.asarray(initial_joints_deg, dtype=np.float64).copy().reshape(-1)
    count = len(joints)
    lower = (
        np.full(count, -np.inf, dtype=np.float64)
        if lower_limits_deg is None
        else np.asarray(lower_limits_deg, dtype=np.float64).reshape(count)
    )
    upper = (
        np.full(count, np.inf, dtype=np.float64)
        if upper_limits_deg is None
        else np.asarray(upper_limits_deg, dtype=np.float64).reshape(count)
    )
    if np.any(lower > upper):
        raise ValueError("A lower joint limit exceeds its upper limit")
    joints = np.clip(joints, lower, upper)
    step_rad = float(np.deg2rad(finite_difference_deg))
    if step_rad <= 0:
        raise ValueError("finite_difference_deg must be positive")

    position_error = float("inf")
    rotation_error_deg = float("inf")
    for iteration in range(1, max_iterations + 1):
        current = np.asarray(kinematics.forward_kinematics(joints), dtype=np.float64)
        position_vector = target[:3, 3] - current[:3, 3]
        rotation_vector = rotation_error_vector(current[:3, :3], target[:3, :3])
        position_error = float(np.linalg.norm(position_vector))
        rotation_error_deg = float(np.rad2deg(np.linalg.norm(rotation_vector)))
        if position_error <= position_tolerance_m and rotation_error_deg <= rotation_tolerance_deg:
            return IKResult(joints, True, iteration - 1, position_error, rotation_error_deg)

        jacobian = np.zeros((6, count), dtype=np.float64)
        for index in range(count):
            perturbed_joints = joints.copy()
            perturbed_joints[index] += finite_difference_deg
            perturbed = np.asarray(kinematics.forward_kinematics(perturbed_joints), dtype=np.float64)
            jacobian[:3, index] = (perturbed[:3, 3] - current[:3, 3]) / step_rad
            jacobian[3:, index] = rotation_error_vector(
                current[:3, :3], perturbed[:3, :3]
            ) / step_rad

        weighted_error = np.concatenate(
            (position_vector, orientation_weight_m_per_rad * rotation_vector)
        )
        weighted_jacobian = jacobian.copy()
        weighted_jacobian[3:, :] *= orientation_weight_m_per_rad
        normal = weighted_jacobian @ weighted_jacobian.T
        delta_rad = weighted_jacobian.T @ np.linalg.solve(
            normal + (damping**2) * np.eye(6, dtype=np.float64), weighted_error
        )
        delta_deg = np.rad2deg(delta_rad)
        largest = float(np.max(np.abs(delta_deg)))
        if largest > max_iteration_step_deg:
            delta_deg *= max_iteration_step_deg / largest
        joints = np.clip(joints + delta_deg, lower, upper)

    return IKResult(joints, False, max_iterations, position_error, rotation_error_deg)


# ---- the calibrated robot ------------------------------------------------------------------ #


class SO101Kinematics:
    """FK and IK on the calibrated URDF in encoder degrees (``model = encoder + zero offsets``).

    IK uses LeRobot's Placo solver when it is installed, else the damped-least-squares solver.
    """

    def __init__(self, annotator):
        self.annotator = annotator
        self.offsets = annotator.joint_zero_offsets_deg
        self.chain = annotator.kinematics
        try:
            from lerobot.model.kinematics import RobotKinematics

            self._placo = RobotKinematics(
                str(self.chain.urdf_path), self.chain.target_frame_name, self.chain.joint_names
            )
        except ImportError:
            self._placo = None

    def forward(self, joints_deg):
        return self.annotator.base_to_tool(joints_deg)

    def inverse(self, joints_deg, target_base_tool, rotation_tolerance_deg=3.0,
                joint_limits_deg=None):
        """Joint angles reaching `target_base_tool`, in encoder degrees; raises if unreachable.

        ``rotation_tolerance_deg`` (fallback solver) is its orientation stopping rule; 180 means
        position priority. ``joint_limits_deg`` = (lower, upper) in encoder degrees narrows the
        URDF limits the fallback solver stays inside.
        """
        encoder = np.asarray(joints_deg, float).reshape(-1)[: len(self.offsets)]
        model = encoder + self.offsets
        if self._placo is not None:
            solved = np.asarray(
                self._placo.inverse_kinematics(
                    model, target_base_tool, position_weight=1.0, orientation_weight=0.05
                ),
                float,
            )
            return solved - self.offsets

        lower, upper = self.chain.joint_limits_deg()
        if joint_limits_deg is not None:
            count = len(self.offsets)
            lower = np.maximum(lower, np.asarray(joint_limits_deg[0], float)[:count] + self.offsets)
            upper = np.minimum(upper, np.asarray(joint_limits_deg[1], float)[:count] + self.offsets)
        result = solve_damped_least_squares_ik(
            self.chain, model, target_base_tool,
            lower_limits_deg=lower, upper_limits_deg=upper,
            rotation_tolerance_deg=float(rotation_tolerance_deg),
        )
        if not result.converged and result.position_error_m > 0.005:
            raise ValueError(
                f"IK did not converge: {result.position_error_m * 1000:.1f} mm and "
                f"{result.rotation_error_deg:.1f} deg from the requested pose"
            )
        return result.joints_deg - self.offsets
