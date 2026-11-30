"""ChArUco boards: detection, pose, intrinsic calibration, and the calibration-config loader."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import yaml

# The image's regions (across, down), and the corners of the board that the used pictures need in each: poses taken in a
# region without them made the hand-eye calibration of our second setup worse.
REGIONS, MIN_REGION_CORNERS = (4, 3), 20


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a calibration YAML config, which must be a mapping."""
    with Path(path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return config


def require_section(config: dict[str, Any], name: str) -> dict[str, Any]:
    """Return the mapping ``config[name]``, raising if it is missing."""
    value = config.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"Missing '{name}' section in configuration")
    return value


@dataclass(frozen=True)
class CharucoSpec:
    squares_x: int
    squares_y: int
    square_length_m: float
    marker_length_m: float
    dictionary: str
    min_corners: int = 12

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "CharucoSpec":
        return cls(
            squares_x=int(config["squares_x"]),
            squares_y=int(config["squares_y"]),
            square_length_m=float(config["square_length_m"]),
            marker_length_m=float(config["marker_length_m"]),
            dictionary=str(config["dictionary"]),
            min_corners=int(config.get("min_corners", 12)),
        )

    def validate(self) -> None:
        if self.squares_x < 3 or self.squares_y < 3:
            raise ValueError("ChArUco board needs at least 3 squares in each direction")
        if not 0 < self.marker_length_m < self.square_length_m:
            raise ValueError("marker_length_m must be positive and smaller than square_length_m")
        if not hasattr(cv2.aruco, self.dictionary):
            raise ValueError(f"OpenCV does not provide ArUco dictionary '{self.dictionary}'")


def make_board(spec: CharucoSpec) -> cv2.aruco.CharucoBoard:
    spec.validate()
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec.dictionary))
    return cv2.aruco.CharucoBoard(
        (spec.squares_x, spec.squares_y),
        spec.square_length_m,
        spec.marker_length_m,
        dictionary,
    )


def detect_charuco(
    image: np.ndarray, board: cv2.aruco.CharucoBoard, min_corners: int
) -> tuple[np.ndarray, np.ndarray] | None:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    if corners is None or ids is None or len(ids) < min_corners:
        return None
    if board.checkCharucoCornersCollinear(ids):
        return None
    return corners.astype(np.float64), ids.astype(np.int32)


def charuco_object_points(board: cv2.aruco.CharucoBoard, ids: np.ndarray) -> np.ndarray:
    all_corners = np.asarray(board.getChessboardCorners(), dtype=np.float64)
    return all_corners[np.asarray(ids, dtype=np.int32).reshape(-1)].reshape(-1, 1, 3)


def image_regions(corners: Iterable[np.ndarray], image_size: tuple[int, int]) -> list[str]:
    """The image's regions, row by row: # for one that the board's corners reached, . for another."""
    (across, down), (width, height) = REGIONS, image_size
    counts = np.zeros((down, across))
    for found in corners:
        x, y = np.asarray(found, dtype=np.float64).reshape(-1, 2).T
        counts += np.histogram2d(y, x, bins=(down, across), range=((0, height), (0, width)))[0]
    return ["".join("#" if count >= MIN_REGION_CORNERS else "." for count in row) for row in counts]


def all_corners(board: cv2.aruco.CharucoBoard, corners: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """The board's inner corners in the image, as an (N, 2) array by id; NaN for one that was not seen."""
    result = np.full((len(board.getChessboardCorners()), 2), np.nan)
    result[np.asarray(ids).reshape(-1)] = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    return result


def pose_of_corners(
    corners: np.ndarray, board: cv2.aruco.CharucoBoard, camera_matrix: np.ndarray, distortion: np.ndarray
) -> np.ndarray:
    """T_camera_board of the corners that ``all_corners`` kept."""
    from .transforms import transform_from_rvec_tvec

    seen = np.flatnonzero(np.isfinite(corners[:, 0]))
    success, rvec, tvec = cv2.solvePnP(
        charuco_object_points(board, seen), corners[seen].reshape(-1, 1, 2), camera_matrix, distortion,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        raise ValueError("the board's pose could not be computed from its corners")
    return transform_from_rvec_tvec(rvec, tvec)


def estimate_board_pose(
    image: np.ndarray,
    board: cv2.aruco.CharucoBoard,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    min_corners: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    detection = detect_charuco(image, board, min_corners)
    if detection is None:
        return None
    corners, ids = detection
    success, rvec, tvec = cv2.solvePnP(
        charuco_object_points(board, ids), corners, camera_matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return None
    return rvec, tvec, corners, ids


def calibrate_intrinsics(
    images: Iterable[np.ndarray], spec: CharucoSpec, max_view_error_px: float = 0.5
) -> tuple[dict[str, Any], list[tuple[np.ndarray, np.ndarray]]]:
    board = make_board(spec)
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    accepted: list[tuple[np.ndarray, np.ndarray]] = []
    accepted_input_indices: list[int] = []
    image_size: tuple[int, int] | None = None

    for input_index, image in enumerate(images):
        if image is None:
            continue
        if image_size is None:
            image_size = (int(image.shape[1]), int(image.shape[0]))
        detection = detect_charuco(image, board, spec.min_corners)
        if detection is None:
            continue
        corners, ids = detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        corners = corners.astype(np.float32)
        # Sub-pixel refinement; a moderate window limits the pull of fine board texture.
        cv2.cornerSubPix(
            gray,
            corners,
            (6, 6),
            (-1, -1),
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-4),
        )
        # calibrateCamera accepts only float32 point vectors (solvePnP also takes float64).
        object_points.append(charuco_object_points(board, ids).astype(np.float32))
        image_points.append(corners.astype(np.float32))
        accepted.append((corners, ids))
        accepted_input_indices.append(input_index)

    if image_size is None or len(object_points) < 12:
        raise ValueError(f"Need at least 12 usable ChArUco images; received {len(object_points)}")

    def solve(indices: list[int]):
        selected_objects = [object_points[index] for index in indices]
        selected_images = [image_points[index] for index in indices]
        solution = cv2.calibrateCamera(selected_objects, selected_images, image_size, None, None)
        rms_value, matrix, distortion_value, rvecs, tvecs = solution
        errors = []
        for object_pts, image_pts, rvec, tvec in zip(
            selected_objects, selected_images, rvecs, tvecs, strict=True
        ):
            projected, _ = cv2.projectPoints(object_pts, rvec, tvec, matrix, distortion_value)
            errors.append(float(np.mean(np.linalg.norm(projected - image_pts, axis=2))))
        return rms_value, matrix, distortion_value, errors

    selected = list(range(len(object_points)))
    # Drop the worst view and refit while it exceeds max_view_error_px, keeping at least 20.
    while len(selected) > 20:
        rms, camera_matrix, distortion, reprojection_errors = solve(selected)
        worst_local = int(np.argmax(reprojection_errors))
        if reprojection_errors[worst_local] <= max_view_error_px:
            break
        del selected[worst_local]
    rms, camera_matrix, distortion, reprojection_errors = solve(selected)
    rejected = sorted(set(range(len(object_points))) - set(selected))

    result: dict[str, Any] = {
        "camera_matrix": camera_matrix.tolist(),
        "distortion": distortion.reshape(-1).tolist(),
        "image_size": list(image_size),
        "rms_reprojection_error_px": float(rms),
        "mean_reprojection_error_px": float(np.mean(reprojection_errors)),
        "max_reprojection_error_px": float(np.max(reprojection_errors)),
        "detected_views": len(object_points),
        "accepted_views": len(selected),
        "regions": image_regions([image_points[index] for index in selected], image_size),
        "used_input_indices": [accepted_input_indices[index] for index in selected],
        "rejected_input_indices": [accepted_input_indices[index] for index in rejected],
        "max_allowed_view_error_px": max_view_error_px,
        "charuco": {
            "squares_x": spec.squares_x,
            "squares_y": spec.squares_y,
            "square_length_m": spec.square_length_m,
            "marker_length_m": spec.marker_length_m,
            "dictionary": spec.dictionary,
        },
    }
    return result, [accepted[index] for index in selected]


def save_intrinsics(path: str | Path, result: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")


def load_intrinsics(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return (
        np.asarray(payload["camera_matrix"], dtype=np.float64),
        np.asarray(payload["distortion"], dtype=np.float64).reshape(-1, 1),
    )
