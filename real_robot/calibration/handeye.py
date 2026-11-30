from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .transforms import (
    average_transforms,
    invert_transform,
    make_transform,
    save_transform_json,
    transform_spread,
)

HAND_EYE_METHODS = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def load_samples(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    payload = np.load(path)
    base_tool = np.asarray(payload["T_base_tool"], dtype=np.float64)
    camera_board = np.asarray(payload["T_camera_board"], dtype=np.float64)
    if base_tool.shape != camera_board.shape or base_tool.ndim != 3 or base_tool.shape[1:] != (4, 4):
        raise ValueError("Sample archive must contain matching (N,4,4) T_base_tool and T_camera_board arrays")
    if len(base_tool) < 10:
        raise ValueError(f"Need at least 10 samples; received {len(base_tool)}")
    return base_tool, camera_board


def _calibrate_handeye(base_tool: np.ndarray, camera_board: np.ndarray, method: int) -> np.ndarray:
    rotations_bt = [item[:3, :3] for item in base_tool]
    translations_bt = [item[:3, 3].reshape(3, 1) for item in base_tool]
    rotations_cb = [item[:3, :3] for item in camera_board]
    translations_cb = [item[:3, 3].reshape(3, 1) for item in camera_board]
    rotation_gc, translation_gc = cv2.calibrateHandEye(
        rotations_bt, translations_bt, rotations_cb, translations_cb, method=method
    )
    return make_transform(rotation_gc, translation_gc)


def solve_eye_in_hand(base_tool: np.ndarray, camera_board: np.ndarray, method: int) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Static board, camera mounted on tool. Return T_tool_camera."""
    tool_camera = _calibrate_handeye(base_tool, camera_board, method)
    base_board_candidates = [base_tool[i] @ tool_camera @ camera_board[i] for i in range(len(base_tool))]
    base_board = average_transforms(base_board_candidates)
    return {"T_tool_camera": tool_camera, "T_base_board": base_board}, transform_spread(
        base_board, base_board_candidates
    )


def solve_eye_to_hand(base_tool: np.ndarray, camera_board: np.ndarray, method: int) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Static camera, ChArUco board rigidly mounted on the tool. Return T_base_camera."""
    # Given inverted FK (T_tool_base), OpenCV's nominal camera-to-gripper result is T_base_camera.
    tool_base = np.asarray([invert_transform(item) for item in base_tool])
    base_camera = _calibrate_handeye(tool_base, camera_board, method)
    tool_board_candidates = [tool_base[i] @ base_camera @ camera_board[i] for i in range(len(base_tool))]
    tool_board = average_transforms(tool_board_candidates)
    return {"T_base_camera": base_camera, "T_tool_board": tool_board}, transform_spread(
        tool_board, tool_board_candidates
    )


def solve_arrays_and_save(
    base_tool: np.ndarray,
    camera_board: np.ndarray,
    output_path: str | Path,
    mode: str,
    method_name: str,
    **metadata: object,
) -> dict[str, float]:
    base_tool = np.asarray(base_tool, dtype=np.float64)
    camera_board = np.asarray(camera_board, dtype=np.float64)
    if base_tool.shape != camera_board.shape or base_tool.ndim != 3 or base_tool.shape[1:] != (4, 4):
        raise ValueError("Samples must be matching (N,4,4) base-tool and camera-board arrays")
    if len(base_tool) < 10:
        raise ValueError(f"Need at least 10 samples; received {len(base_tool)}")
    method_name = method_name.upper()
    if method_name not in HAND_EYE_METHODS:
        raise ValueError(f"Unknown method '{method_name}', choose from {sorted(HAND_EYE_METHODS)}")
    if mode == "eye_in_hand":
        transforms, residual = solve_eye_in_hand(base_tool, camera_board, HAND_EYE_METHODS[method_name])
    elif mode == "eye_to_hand":
        transforms, residual = solve_eye_to_hand(base_tool, camera_board, HAND_EYE_METHODS[method_name])
    else:
        raise ValueError("mode must be 'eye_in_hand' or 'eye_to_hand'")
    save_transform_json(
        output_path,
        transforms,
        mode=mode,
        method=method_name,
        samples=int(len(base_tool)),
        residual=residual,
        **metadata,
    )
    return residual
