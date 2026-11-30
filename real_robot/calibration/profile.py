from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..so101 import JOINT_NAMES

ARM_JOINT_NAMES = JOINT_NAMES[:-1]

DEFAULT_THRESHOLDS = {
    "intrinsics_mean_reprojection_error_px": 0.5,
    "handeye_translation_rmse_m": 0.005,
    "handeye_rotation_rmse_deg": 1.0,
    "urdf_zero_held_out_translation_rmse_m": 0.005,
    "urdf_zero_held_out_rotation_rmse_deg": 1.0,
    "table_plane_rmse_m": 0.003,
    "table_plane_max_abs_m": 0.006,
}

DEFAULT_ARTIFACTS = {
    "top_intrinsics": "final/top_intrinsics.json",
    "wrist_intrinsics": "final/wrist_intrinsics.json",
    "urdf_zero": "final/urdf_zero_calibration.json",
    "wrist_handeye": "final/wrist_handeye.json",
    "top_extrinsics": "final/top_extrinsics.json",
    "table_plane": "final/table_plane.json",
    "top_handeye_samples": "raw/top_handeye_samples.npz",
    "wrist_handeye_samples": "raw/wrist_handeye_samples.npz",
}


def load_profile(profile_dir: str | Path) -> tuple[Path, dict[str, Any]]:
    root = Path(profile_dir).resolve()
    manifest_path = root / "profile.yaml"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Calibration profile manifest not found: {manifest_path}")
    payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping in {manifest_path}")
    if int(payload.get("schema_version", 0)) != 1:
        raise ValueError(f"Unsupported calibration profile schema in {manifest_path}")
    return root, payload


def _camera_config(
    *,
    device: int,
    width: int,
    height: int,
    follower_port: str,
    follower_id: str,
    leader_port: str,
    leader_id: str,
    board: dict[str, Any],
    urdf_path: str,
) -> dict[str, Any]:
    return {
        "charuco": dict(board),
        "camera": {"device": int(device), "width": int(width), "height": int(height)},
        "robot": {
            "port": follower_port,
            "id": follower_id,
            "leader_port": leader_port,
            "leader_id": leader_id,
            "urdf_path": urdf_path,
            "target_frame": "gripper_frame_link",
            "joint_names": list(ARM_JOINT_NAMES),
            # Zero until the held-out URDF-zero check passes; then set it in both configs and re-solve both hand-eyes.
            "joint_zero_offsets_deg": [0.0] * len(ARM_JOINT_NAMES),
        },
    }


def create_profile(
    profile_dir: str | Path,
    *,
    profile_id: str,
    follower_port: str,
    leader_port: str,
    follower_id: str,
    leader_id: str,
    top_camera: int,
    wrist_camera: int,
    width: int,
    height: int,
    squares_x: int,
    squares_y: int,
    square_length_m: float,
    marker_length_m: float,
    dictionary: str,
    min_corners: int,
    urdf_path: str,
) -> Path:
    root = Path(profile_dir).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty profile directory: {root}")
    for directory in ("configs", "motor", "raw/top_intrinsics_images", "raw/wrist_intrinsics_images", "final", "diagnostics"):
        (root / directory).mkdir(parents=True, exist_ok=True)

    board = {
        "squares_x": int(squares_x),
        "squares_y": int(squares_y),
        "square_length_m": float(square_length_m),
        "marker_length_m": float(marker_length_m),
        "dictionary": dictionary,
        "min_corners": int(min_corners),
    }
    common = {
        "width": width,
        "height": height,
        "follower_port": follower_port,
        "follower_id": follower_id,
        "leader_port": leader_port,
        "leader_id": leader_id,
        "board": board,
        "urdf_path": urdf_path,
    }
    top = _camera_config(device=top_camera, **common)
    wrist = _camera_config(device=wrist_camera, **common)
    (root / "configs/top.yaml").write_text(yaml.safe_dump(top, sort_keys=False), encoding="utf-8")
    (root / "configs/wrist.yaml").write_text(yaml.safe_dump(wrist, sort_keys=False), encoding="utf-8")

    manifest = {
        "schema_version": 1,
        "profile_id": profile_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "declared_status": "draft",
        "units": {"length": "metre", "angle": "degree", "image_error": "pixel"},
        "transform_convention": "T_parent_child maps homogeneous coordinates from child frame to parent frame.",
        "hardware": {
            "robot": "SO-ARM101",
            "follower": {"port": follower_port, "id": follower_id},
            "leader": {"port": leader_port, "id": leader_id},
            "top_camera": {"device": top_camera, "width": width, "height": height},
            "wrist_camera": {"device": wrist_camera, "width": width, "height": height},
            "urdf": urdf_path,
        },
        "charuco": board,
        "configs": {"top": "configs/top.yaml", "wrist": "configs/wrist.yaml"},
        "artifacts": dict(DEFAULT_ARTIFACTS),
        "thresholds": dict(DEFAULT_THRESHOLDS),
        "notes": [
            "LeRobot motor calibration is separate from URDF geometric-zero correction.",
            "Do not edit camera focus, zoom, resolution, mounts, robot base, or table after acceptance.",
        ],
    }
    (root / "profile.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return root


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _check_transform(value: Any, name: str) -> list[str]:
    errors: list[str] = []
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        return [f"{name} is not a finite 4x4 matrix"]
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8):
        errors.append(f"{name} has an invalid homogeneous last row")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4):
        errors.append(f"{name} rotation is not orthonormal")
    if not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1e-4):
        errors.append(f"{name} rotation determinant is not +1")
    return errors


@dataclass
class QualityCheck:
    name: str
    status: str
    measured: dict[str, float]
    limits: dict[str, float]
    messages: list[str]


def validate_profile(profile_dir: str | Path) -> dict[str, Any]:
    root, profile = load_profile(profile_dir)
    thresholds = {**DEFAULT_THRESHOLDS, **profile.get("thresholds", {})}
    artifacts = {**DEFAULT_ARTIFACTS, **profile.get("artifacts", {})}
    checks: list[QualityCheck] = []
    missing: list[str] = []

    config_payloads: dict[str, dict[str, Any]] = {}
    config_messages: list[str] = []
    for camera in ("top", "wrist"):
        relative = profile.get("configs", {}).get(camera)
        path = root / str(relative) if relative else None
        if path is None or not path.is_file():
            missing.append(f"{camera}_config")
            continue
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            config_messages.append(f"{camera} config is not a YAML mapping")
            continue
        config_payloads[camera] = payload
        camera_config = payload.get("camera", {})
        expected_camera = profile["hardware"][f"{camera}_camera"]
        for key in ("device", "width", "height"):
            if camera_config.get(key) != expected_camera.get(key):
                config_messages.append(f"{camera} camera.{key} differs from profile")
        board = payload.get("charuco", {})
        for key in ("squares_x", "squares_y", "square_length_m", "marker_length_m", "dictionary", "min_corners"):
            if board.get(key) != profile["charuco"].get(key):
                config_messages.append(f"{camera} charuco.{key} differs from profile")
        robot = payload.get("robot", {})
        if list(robot.get("joint_names", [])) != list(ARM_JOINT_NAMES):
            config_messages.append(f"{camera} robot.joint_names differs from SO101 profile convention")
        if robot.get("urdf_path") != profile["hardware"].get("urdf"):
            config_messages.append(f"{camera} robot.urdf_path differs from profile")

    config_offsets: np.ndarray | None = None
    if len(config_payloads) == 2:
        offsets = {
            camera: np.asarray(payload.get("robot", {}).get("joint_zero_offsets_deg"), dtype=np.float64)
            for camera, payload in config_payloads.items()
        }
        for camera, values in offsets.items():
            if values.shape != (5,) or not np.all(np.isfinite(values)):
                config_messages.append(f"{camera} robot.joint_zero_offsets_deg is invalid")
        if all(values.shape == (5,) for values in offsets.values()):
            if not np.allclose(offsets["top"], offsets["wrist"], atol=1e-9):
                config_messages.append("top and wrist joint_zero_offsets_deg differ")
            else:
                config_offsets = offsets["top"]
    if config_payloads:
        checks.append(
            QualityCheck(
                "config_consistency",
                "pass" if not config_messages and len(config_payloads) == 2 else "fail",
                {},
                {},
                config_messages,
            )
        )

    def artifact(name: str) -> Path | None:
        path = root / str(artifacts[name])
        if not path.is_file():
            missing.append(name)
            return None
        return path

    for camera in ("top", "wrist"):
        path = artifact(f"{camera}_intrinsics")
        if path is None:
            continue
        payload = _load_json(path)
        messages: list[str] = []
        matrix = np.asarray(payload.get("camera_matrix"), dtype=np.float64)
        distortion = np.asarray(payload.get("distortion"), dtype=np.float64)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            messages.append("camera_matrix is not finite 3x3")
        if distortion.ndim != 1 or len(distortion) < 4 or not np.all(np.isfinite(distortion)):
            messages.append("distortion is invalid")
        expected_size = [profile["hardware"][f"{camera}_camera"]["width"], profile["hardware"][f"{camera}_camera"]["height"]]
        if list(payload.get("image_size", [])) != expected_size:
            messages.append(f"image_size does not match profile {expected_size}")
        board = payload.get("charuco", {})
        for key in ("squares_x", "squares_y", "square_length_m", "marker_length_m", "dictionary"):
            if board.get(key) != profile["charuco"].get(key):
                messages.append(f"intrinsics ChArUco {key} differs from profile")
        mean = float(payload.get("mean_reprojection_error_px", float("inf")))
        limit = float(thresholds["intrinsics_mean_reprojection_error_px"])
        checks.append(QualityCheck(f"{camera}_intrinsics", "pass" if mean <= limit and not messages else "fail", {"mean_reprojection_error_px": mean}, {"max_mean_reprojection_error_px": limit}, messages))

    for name, transform_key in (("wrist_handeye", "T_tool_camera"), ("top_extrinsics", "T_base_camera")):
        path = artifact(name)
        if path is None:
            continue
        payload = _load_json(path)
        residual = payload.get("residual", {})
        translation = float(residual.get("translation_rmse_m", float("inf")))
        rotation = float(residual.get("rotation_rmse_deg", float("inf")))
        messages = _check_transform(payload.get("transforms", {}).get(transform_key), transform_key)
        translation_limit = float(thresholds["handeye_translation_rmse_m"])
        rotation_limit = float(thresholds["handeye_rotation_rmse_deg"])
        status = "pass" if translation <= translation_limit and rotation <= rotation_limit and not messages else "fail"
        checks.append(QualityCheck(name, status, {"translation_rmse_m": translation, "rotation_rmse_deg": rotation}, {"max_translation_rmse_m": translation_limit, "max_rotation_rmse_deg": rotation_limit}, messages))

    path = artifact("urdf_zero")
    if path is not None:
        payload = _load_json(path)
        translation = float(payload.get("held_out_translation_rmse_mm", float("inf"))) / 1000.0
        rotation = float(payload.get("held_out_rotation_rmse_deg", float("inf")))
        translation_limit = float(thresholds["urdf_zero_held_out_translation_rmse_m"])
        rotation_limit = float(thresholds["urdf_zero_held_out_rotation_rmse_deg"])
        offsets = np.asarray(payload.get("joint_zero_offsets_deg"), dtype=np.float64)
        messages = [] if offsets.shape == (5,) and np.all(np.isfinite(offsets)) else ["joint_zero_offsets_deg is invalid"]
        if config_offsets is not None and offsets.shape == (5,) and not np.allclose(
            offsets, config_offsets, atol=0.01
        ):
            messages.append("accepted URDF-zero offsets do not match both camera configs")
        status = "pass" if translation <= translation_limit and rotation <= rotation_limit and not messages else "fail"
        checks.append(QualityCheck("urdf_zero", status, {"held_out_translation_rmse_m": translation, "held_out_rotation_rmse_deg": rotation}, {"max_held_out_translation_rmse_m": translation_limit, "max_held_out_rotation_rmse_deg": rotation_limit}, messages))

    path = artifact("table_plane")
    if path is not None:
        payload = _load_json(path)
        normal = np.asarray(payload.get("normal_base"), dtype=np.float64)
        messages = []
        if normal.shape != (3,) or not np.all(np.isfinite(normal)) or not math.isclose(float(np.linalg.norm(normal)), 1.0, abs_tol=1e-4):
            messages.append("normal_base is not a finite unit vector")
        rmse = float(payload.get("plane_fit_rmse_m", payload.get("height_rmse_m", float("inf"))))
        maximum = float(payload.get("plane_fit_max_abs_m", payload.get("height_max_abs_m", float("inf"))))
        rmse_limit = float(thresholds["table_plane_rmse_m"])
        max_limit = float(thresholds["table_plane_max_abs_m"])
        status = "pass" if rmse <= rmse_limit and maximum <= max_limit and not messages else "fail"
        checks.append(QualityCheck("table_plane", status, {"plane_rmse_m": rmse, "plane_max_abs_m": maximum}, {"max_plane_rmse_m": rmse_limit, "max_plane_abs_m": max_limit}, messages))

    for sample_name in ("top_handeye_samples", "wrist_handeye_samples"):
        path = artifact(sample_name)
        if path is None:
            continue
        try:
            archive = np.load(path)
            count = int(len(archive["T_camera_board"]))
            messages = [] if count >= 18 and "joint_positions_deg" in archive else ["need >=18 samples including joint_positions_deg"]
        except Exception as exc:
            count = 0
            messages = [f"cannot read NPZ: {exc}"]
        checks.append(QualityCheck(sample_name, "pass" if not messages else "fail", {"samples": float(count)}, {"min_samples": 18.0}, messages))

    failures = [check.name for check in checks if check.status != "pass"]
    status = "incomplete" if missing else ("provisional" if failures else "accepted")
    return {
        "schema_version": 1,
        "profile_id": profile.get("profile_id", root.name),
        "profile_dir": ".",
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "missing_artifacts": missing,
        "failed_checks": failures,
        "checks": [check.__dict__ for check in checks],
    }
