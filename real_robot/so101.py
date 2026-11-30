"""SO-ARM101 constants and small helpers shared by collection, perception, training and control."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

# Order of every joint vector: LeRobot features, recorded actions, policy outputs.
JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

# Memory-bank estimator identity: the camera the masks come from, the ground estimator, and
# the base-frame point whose table height a memory records as table_z.
TOP_CAMERA = "observation.images.top"
GROUND_ESTIMATOR = "undistorted_general_plane"
TABLE_Z_SAMPLE_XY = (0.32, 0.06)

# SAM 3 phrase per object (the instruction's noun is not used) and the default place target.
TRACK_PHRASES = {
    "carrot": "cream carrot toy",
    "banana": "yellow banana",
    "orange": "ball",
}
PLATE_PHRASE = "black plate"


def object_of(task: str) -> str:
    """Which known object an instruction names, e.g. 'Put the carrot on ...' -> carrot."""
    lowered = task.lower()
    for name in TRACK_PHRASES:
        if name in lowered:
            return name
    raise ValueError(f"No known object in task {task!r}; expected one of {sorted(TRACK_PHRASES)}")


def target_of(task: str) -> str:
    """The plate an instruction names: 'Put the carrot on the white plate.' -> 'white plate'."""
    match = re.search(r"\bon the ([a-z]+) plate\b", task.lower())
    if match is None:
        raise ValueError(f"No '<colour> plate' target in task {task!r}")
    return f"{match.group(1)} plate"


def estimator_identity(image_hw: tuple[int, int]) -> dict[str, Any]:
    """Memory metadata that must equal the live estimator's, for a top frame of `image_hw`."""
    return {
        "camera": TOP_CAMERA,
        "image_hw": [int(image_hw[0]), int(image_hw[1])],
        "ground_estimator": GROUND_ESTIMATOR,
        "two_view": False,
        "robot": "so101",
    }


def memory_metadata(data: Any) -> dict[str, Any]:
    """The JSON ``metadata`` entry of a loaded memory ``.npz``."""
    import numpy as np

    return json.loads(str(np.asarray(data["metadata"]).item()))


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's bytes, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_yaml(path: Path) -> dict[str, Any]:
    """A YAML file that must hold a mapping."""
    import yaml

    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return value


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON record to a ``.jsonl`` log, creating its directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
