from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


def make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Return T_parent_child, mapping homogeneous child coordinates into parent."""
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    transform[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return transform


def invert_transform(transform: np.ndarray) -> np.ndarray:
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ translation
    return inverse


def transform_from_rvec_tvec(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    return make_transform(rotation, np.asarray(tvec, dtype=np.float64).reshape(3))


def rotation_angle_deg(rotation: np.ndarray) -> float:
    cosine = float(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def average_transforms(transforms: Iterable[np.ndarray]) -> np.ndarray:
    items = [np.asarray(item, dtype=np.float64) for item in transforms]
    if not items:
        raise ValueError("At least one transform is required")
    # The closest proper rotation to the arithmetic mean is the orthogonal Procrustes mean.
    u, _, vh = np.linalg.svd(np.sum([item[:3, :3] for item in items], axis=0))
    rotation = u @ vh
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vh
    translation = np.mean([item[:3, 3] for item in items], axis=0)
    return make_transform(rotation, translation)


def transform_spread(reference: np.ndarray, transforms: Iterable[np.ndarray]) -> dict[str, float]:
    translation_errors: list[float] = []
    rotation_errors: list[float] = []
    for transform in transforms:
        delta = invert_transform(reference) @ transform
        translation_errors.append(float(np.linalg.norm(delta[:3, 3])))
        rotation_errors.append(rotation_angle_deg(delta[:3, :3]))
    return {
        "translation_rmse_m": float(np.sqrt(np.mean(np.square(translation_errors)))),
        "translation_max_m": float(np.max(translation_errors)),
        "rotation_rmse_deg": float(np.sqrt(np.mean(np.square(rotation_errors)))),
        "rotation_max_deg": float(np.max(rotation_errors)),
    }


def save_transform_json(path: str | Path, transforms: dict[str, np.ndarray], **metadata: object) -> None:
    serialised = {
        "convention": "T_parent_child maps homogeneous coordinates from child to parent.",
        **metadata,
        "transforms": {name: np.asarray(value, dtype=float).tolist() for name, value in transforms.items()},
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(serialised, indent=2), encoding="utf-8")


def load_transform_json(path: str | Path, name: str) -> np.ndarray:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        transform = np.asarray(payload["transforms"][name], dtype=np.float64)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Transform '{name}' is not present in {path}") from exc
    if transform.shape != (4, 4):
        raise ValueError(f"Transform '{name}' in {path} is not 4x4")
    return transform
