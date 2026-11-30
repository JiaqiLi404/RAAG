"""What the robot computer and the inference computer exchange beside arrays: images, and the identity of a calibration."""

from __future__ import annotations

import base64
import hashlib

import numpy as np

from ...so101 import REPO_ROOT
from .robot_io import active_calibration_dir

# What RAAG's geometry is computed with (perception.annotate): the results of a calibration, and the arm.
GEOMETRY = ("top_intrinsics", "top_extrinsics", "table_plane", "urdf_zero_calibration")
URDF = REPO_ROOT / "real_robot/assets/so101/so101_new_calib.urdf"


def calibration_identity() -> dict[str, str] | None:
    """The active calibration, as the two computers compare theirs; None without one.

    It covers the geometry, the arms' motors and the URDF, and is the same wherever the profile lies, with either line
    ending and beside other files.
    """
    try:
        profile = active_calibration_dir().parent
    except FileNotFoundError:
        return None
    files = [profile / f"final/{name}.json" for name in GEOMETRY] + sorted(
        (profile / "motor").glob("*.json"), key=lambda path: path.name)
    digest = hashlib.sha256()
    for path in [*files, URDF]:
        content = path.read_bytes().replace(b"\r\n", b"\n") if path.is_file() else b""
        digest.update(f"{path.name} {len(content)}\n".encode())
        digest.update(content)
    return {"profile": profile.name, "sha256": digest.hexdigest()}


def encode_png(image: np.ndarray) -> str:
    """An RGB image, or a mask, as text."""
    import cv2

    image = np.asarray(image)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        image = (image > 0).astype(np.uint8) * 255
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("failed to encode an image")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def decode_png(text: str) -> np.ndarray:
    """The RGB image, or the mask, of ``encode_png``."""
    import cv2

    image = cv2.imdecode(np.frombuffer(base64.b64decode(text), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("not a PNG image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else image > 0
