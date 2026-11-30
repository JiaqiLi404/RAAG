"""Tracked masks plus the arm's joints -> the `RelationalObs` RAAG retrieves on.

Same fields and `raag.core.image` helpers as the simulator adapters. Ground points are undistorted
and intersected with the calibrated table plane, identically at bank time and at run time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..calibration.transforms import invert_transform
from ..kinematics import URDFKinematics, quat_wxyz
from ..so101 import REPO_ROOT

DEFAULT_URDF = REPO_ROOT / "real_robot/assets/so101/so101_new_calib.urdf"
DEFAULT_TARGET_FRAME = "gripper_frame_link"


def pixel_to_base_ray(
    pixel_xy: tuple[float, float] | np.ndarray,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    base_camera: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Undistort an image point and return its base-frame camera centre and unit ray."""
    point = np.asarray(pixel_xy, dtype=np.float64).reshape(1, 1, 2)
    normalised = cv2.undistortPoints(point, camera_matrix, distortion)[0, 0]
    direction_camera = np.array([normalised[0], normalised[1], 1.0], dtype=np.float64)
    direction_camera /= np.linalg.norm(direction_camera)
    direction_base = base_camera[:3, :3] @ direction_camera
    direction_base /= np.linalg.norm(direction_base)
    return base_camera[:3, 3].copy(), direction_base


def intersect_ray_with_plane(
    origin: np.ndarray, direction: np.ndarray, normal: np.ndarray, offset: float
) -> np.ndarray:
    """Intersect origin + lambda*direction with normal.dot(x) + offset = 0."""
    denominator = float(np.dot(normal, direction))
    if abs(denominator) < 1e-8:
        raise ValueError("Viewing ray is parallel to the calibrated table plane")
    distance = -float(np.dot(normal, origin) + offset) / denominator
    if distance <= 0:
        raise ValueError("Table intersection is behind the camera; check T_base_camera convention")
    return origin + distance * direction


def pixel_to_table_point(
    pixel_xy: tuple[float, float] | np.ndarray,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    base_camera: np.ndarray,
    table_normal: np.ndarray,
    table_offset: float,
) -> np.ndarray:
    """Base-frame point where an image point's undistorted ray meets the table plane."""
    origin, direction = pixel_to_base_ray(pixel_xy, camera_matrix, distortion, base_camera)
    return intersect_ray_with_plane(origin, direction, np.asarray(table_normal, dtype=float), table_offset)


@dataclass
class TopCamera:
    """The base-fixed camera the metric annotation is computed from."""

    matrix: np.ndarray        # (3,3) K
    distortion: np.ndarray    # (5,)
    base_camera: np.ndarray   # (4,4) T_base_camera
    width: int
    height: int


@dataclass
class TablePlane:
    """normal . p + offset = 0, in the robot base frame."""

    normal: np.ndarray
    offset: float


class SO101Annotator:
    """Load the frozen calibration once; annotate frames with it."""

    def __init__(self, profile_dir: str | Path, urdf_path: str | Path | None = None):
        self.profile_dir = Path(profile_dir).resolve()
        final = self.profile_dir / "final"

        intrinsics = json.loads((final / "top_intrinsics.json").read_text(encoding="utf-8"))
        extrinsics = json.loads((final / "top_extrinsics.json").read_text(encoding="utf-8"))
        plane = json.loads((final / "table_plane.json").read_text(encoding="utf-8"))
        zero = json.loads((final / "urdf_zero_calibration.json").read_text(encoding="utf-8"))

        width, height = intrinsics["image_size"]
        self.camera = TopCamera(
            matrix=np.asarray(intrinsics["camera_matrix"], dtype=np.float64),
            distortion=np.asarray(intrinsics["distortion"], dtype=np.float64).reshape(-1),
            base_camera=np.asarray(
                extrinsics["transforms"]["T_base_camera"], dtype=np.float64
            ),
            width=int(width),
            height=int(height),
        )
        normal = np.asarray(plane["normal_base"], dtype=np.float64)
        self.table = TablePlane(
            normal=normal / np.linalg.norm(normal), offset=float(plane["offset_m"])
        )

        self.joint_names: list[str] = list(zero["joint_names"])
        self.joint_zero_offsets_deg = np.asarray(
            zero["joint_zero_offsets_deg"], dtype=np.float64
        )

        self.kinematics = URDFKinematics(
            urdf_path=str(urdf_path or DEFAULT_URDF),
            target_frame_name=DEFAULT_TARGET_FRAME,
            joint_names=self.joint_names,
        )
        self.camera_base = invert_transform(self.camera.base_camera)

    # ---- robot ------------------------------------------------------------- #

    def base_to_tool(self, joints_deg: np.ndarray) -> np.ndarray:
        """Base-to-tool FK of encoder degrees (``model = encoder + joint_zero_offsets_deg``)."""
        encoder = np.asarray(joints_deg, dtype=np.float64).reshape(-1)
        count = len(self.joint_names)
        if encoder.size < count:
            raise ValueError(
                f"need at least {count} joints {self.joint_names}, got {encoder.size}"
            )
        return self.kinematics.forward_kinematics(
            encoder[:count] + self.joint_zero_offsets_deg
        )

    def base_to_tools(self, joints_deg: np.ndarray) -> np.ndarray:
        """``base_to_tool`` of every row, ``(N, 4, 4)``."""
        encoder = np.asarray(joints_deg, dtype=np.float64)
        count = len(self.joint_names)
        if encoder.ndim != 2 or encoder.shape[1] < count:
            raise ValueError(f"need (N, {count}) joints {self.joint_names}, got {encoder.shape}")
        return self.kinematics.forward_kinematics_batch(encoder[:, :count] + self.joint_zero_offsets_deg)

    def project_to_image(self, point_base: np.ndarray) -> np.ndarray:
        """Base-frame point -> pixel, distortion included. nan when behind the camera."""
        in_camera = (
            self.camera_base[:3, :3] @ np.asarray(point_base, dtype=np.float64)
            + self.camera_base[:3, 3]
        )
        if in_camera[2] <= 1e-6:
            return np.array([np.nan, np.nan], dtype=np.float32)
        pixels, _ = cv2.projectPoints(
            in_camera.reshape(1, 1, 3),
            np.zeros(3),
            np.zeros(3),
            self.camera.matrix,
            self.camera.distortion,
        )
        return pixels.reshape(2).astype(np.float32)

    def plane_z_at(self, xy) -> float:
        """Table height at a base-frame (x, y) on the calibrated plane."""
        nx, ny, nz = self.table.normal
        return float(-(self.table.offset + nx * float(xy[0]) + ny * float(xy[1])) / nz)

    # ---- masks -------------------------------------------------------------- #

    def _ground_point(self, mask):
        """Table-plane (x, y, z) under the mask's centroid, or None."""
        from raag.core import image as IU

        if mask is None:
            return None
        pixel = IU.mask_centroid_pixel(mask)
        if pixel is None:
            return None
        try:
            return pixel_to_table_point(
                pixel,
                self.camera.matrix,
                self.camera.distortion,
                self.camera.base_camera,
                self.table.normal,
                self.table.offset,
            )
        except ValueError:
            return None

    def _table_orientation(self, mask, span_px: float = 8.0):
        """(long-axis angle in the table plane, elongation 0..1), or None.

        As `raag.core.image.mask_table_orientation`: both ends of the image major axis are
        back-projected and the angle is measured on the table.
        """
        from raag.core import image as IU

        geometry = IU.mask_geom(mask)
        if geometry is None:
            return None
        cx, cy = geometry["px"]
        dx, dy = np.cos(geometry["theta"]), np.sin(geometry["theta"])
        ends = []
        for sign in (+1.0, -1.0):
            try:
                ends.append(
                    pixel_to_table_point(
                        (cx + sign * span_px * dx, cy + sign * span_px * dy),
                        self.camera.matrix,
                        self.camera.distortion,
                        self.camera.base_camera,
                        self.table.normal,
                        self.table.offset,
                    )
                )
            except ValueError:
                return None
        angle = float(np.arctan2(ends[0][1] - ends[1][1], ends[0][0] - ends[1][0]))
        return (angle + np.pi / 2) % np.pi - np.pi / 2, float(geometry["elong"])

    @staticmethod
    def _ann_one(mask):
        """(center_uv, area, bbox_wh, theta, phi, vis) for one role's mask, as `ManiSkillScene._ann_one`."""
        from raag.core import image as IU

        geometry = IU.mask_geom(mask)
        if geometry is None:
            return (
                np.array([np.nan, np.nan], np.float32),
                0.0,
                np.array([np.nan, np.nan], np.float32),
                float("nan"),
                np.zeros((16, 16), np.uint8),
                0,
            )
        return (
            np.asarray(geometry["center_uv"], np.float32),
            float(geometry["area"]),
            np.asarray(geometry["bbox_wh"], np.float32),
            float(geometry["theta"]),
            IU.phi16(mask),
            1,
        )

    # ---- the frame ---------------------------------------------------------- #

    def annotate(
        self,
        joints_deg: np.ndarray,
        obj_mask: np.ndarray | None,
        tgt_mask: np.ndarray | None,
        image_hw: tuple[int, int] | None = None,
        rgb: np.ndarray | None = None,
    ):
        """One frame of masks + joints -> the annotation RAAG retrieves on.

        Args:
            joints_deg: the 6 SO101 joint positions in `JOINT_FEATURE_NAMES` order, degrees.
            obj_mask: (H, W) bool mask of the grasp target, or None when the tracker lost it.
            tgt_mask: (H, W) bool mask of the place target, or None.
            image_hw: (height, width) the masks are defined on; defaults to the calibrated
                full-resolution frame.
            rgb: optional frame, carried for video overlay only and never saved.
        """
        from raag.core.interfaces import RelationalObs

        height, width = image_hw or (self.camera.height, self.camera.width)
        oc, oa, ob, ot, ophi, ov = self._ann_one(obj_mask)
        tc, ta, tb, tt, tphi, tv = self._ann_one(tgt_mask)

        joints = np.asarray(joints_deg, dtype=np.float64).reshape(-1)
        base_tool = self.base_to_tool(joints)
        translation = base_tool[:3, 3]
        eef_pose = np.concatenate(
            [translation.astype(np.float32), quat_wxyz(base_tool[:3, :3])]
        )
        pixel = self.project_to_image(translation)
        grip_uv = (
            np.array([pixel[0] / width, pixel[1] / height], np.float32)
            if np.all(np.isfinite(pixel))
            else np.array([np.nan, np.nan], np.float32)
        )

        obj_ground = self._ground_point(obj_mask)
        tgt_ground = self._ground_point(tgt_mask)
        orientation = self._table_orientation(obj_mask)
        obj_table_theta, obj_elong = orientation if orientation else (float("nan"), 0.0)

        # Table height under the object, else under the target, else under the tool.
        reference = obj_ground if obj_ground is not None else tgt_ground
        table_z = (
            float(reference[2]) if reference is not None else self.plane_z_at(translation[:2])
        )
        nan2 = np.array([np.nan, np.nan], np.float32)

        return RelationalObs(
            obj_center=oc, obj_area=oa, obj_bbox=ob, obj_theta=ot, obj_phi=ophi, obj_vis=ov,
            tgt_center=tc, tgt_area=ta, tgt_bbox=tb, tgt_theta=tt, tgt_phi=tphi, tgt_vis=tv,
            grip_uv=grip_uv, eef_pose=eef_pose,
            # Joint 5 is the gripper, on the scale of `raag.core.embodiment.SO101` (larger = more open).
            grip_open=float(joints[5]) if joints.size > 5 else float("nan"),
            obj_ground_xy=(nan2 if obj_ground is None else obj_ground[:2].astype(np.float32)),
            tgt_ground_xy=(nan2 if tgt_ground is None else tgt_ground[:2].astype(np.float32)),
            obj_table_theta=float(obj_table_theta), obj_elong=float(obj_elong),
            table_z=table_z,
            rgb=rgb, obj_mask=obj_mask, tgt_mask=tgt_mask, grip_mask=None,
        )

    def fingerprint(self) -> dict[str, Any]:
        """The calibration identity a bank records and deployment must match."""
        return {
            "profile": self.profile_dir.name,
            "table_normal": [round(float(v), 6) for v in self.table.normal],
            "table_offset_m": round(float(self.table.offset), 6),
            "joint_zero_offsets_deg": [
                round(float(v), 4) for v in self.joint_zero_offsets_deg
            ],
            "camera_fx": round(float(self.camera.matrix[0, 0]), 3),
            "image_size": [self.camera.width, self.camera.height],
            "undistorted": True,
            "plane_model": "general",
            "target_frame": DEFAULT_TARGET_FRAME,
        }
