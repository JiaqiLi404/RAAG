from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from ..so101 import JOINT_NAMES, REPO_ROOT

COLLECTION_CONFIG_DIR = REPO_ROOT / "real_robot" / "configs" / "collection"
DEFAULT_COLLECTION_CONFIG = "put_on_plate_120"

# LeRobot's feature names for the joints, in the canonical order.
JOINT_FEATURE_NAMES = [f"{name}.pos" for name in JOINT_NAMES]

ALLOWED_PURPOSES = {"training_demo"}


def available_collection_configs() -> dict[str, Path]:
    """Return runnable leaf configs by short name, excluding ``_base`` files."""
    configs: dict[str, Path] = {}
    for path in COLLECTION_CONFIG_DIR.rglob("*.yaml"):
        relative = path.relative_to(COLLECTION_CONFIG_DIR)
        if any(part.startswith("_") for part in relative.parts):
            continue
        configs[relative.with_suffix("").as_posix()] = path.resolve()
    return dict(sorted(configs.items()))


def resolve_collection_config(selector: str | Path | None) -> Path:
    """Resolve a short config name or a repository-relative/absolute path."""
    value = str(selector or DEFAULT_COLLECTION_CONFIG).replace("\\", "/")
    configs = available_collection_configs()
    short_name = value.removesuffix(".yaml")
    if short_name in configs:
        return configs[short_name]

    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = REPO_ROOT / candidate
    candidate = candidate.resolve()
    if candidate.is_file():
        return candidate

    names = ", ".join(configs) or "(none)"
    raise FileNotFoundError(f"Unknown collection config {value!r}. Available: {names}")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _load_with_extends(source: Path, stack: tuple[Path, ...] = ()) -> dict[str, Any]:
    source = source.resolve()
    if source in stack:
        chain = " -> ".join(str(path) for path in (*stack, source))
        raise ValueError(f"Cyclic collection config inheritance: {chain}")
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Collection config must be a mapping: {source}")
    parent = payload.pop("extends", None)
    if parent is None:
        return payload
    parent_path = Path(str(parent))
    if not parent_path.is_absolute():
        parent_path = source.parent / parent_path
    return _deep_merge(_load_with_extends(parent_path, (*stack, source)), payload)


def load_collection_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a collection config, resolving relative ``extends``."""
    source = Path(path)
    payload = _load_with_extends(source)
    if int(payload.get("schema_version", 0)) != 1:
        raise ValueError(f"Unsupported collection config: {source}")
    for key in ("dataset", "lerobot", "recording", "scene_contract", "batches"):
        if key not in payload:
            raise ValueError(f"Collection config is missing {key!r}: {source}")

    dataset = payload["dataset"]
    for key in ("dataset_id", "repo_id", "root", "calibration_profile"):
        if not dataset.get(key):
            raise ValueError(f"dataset.{key} is required: {source}")

    lerobot = payload["lerobot"]
    for key in ("robot", "teleop", "dataset"):
        if key not in lerobot:
            raise ValueError(f"lerobot.{key} is required: {source}")
    recording = payload["recording"]
    if int(recording.get("fps", 0)) <= 0:
        raise ValueError("recording.fps must be positive")
    if int(lerobot["dataset"].get("fps", 0)) != int(recording["fps"]):
        raise ValueError("lerobot.dataset.fps must match recording.fps")
    if recording.get("action_semantics") != "absolute_joint_target_degrees":
        raise ValueError("SO101 collection requires absolute_joint_target_degrees")
    if not bool(lerobot["robot"].get("use_degrees", False)):
        raise ValueError("SO101 collection requires lerobot.robot.use_degrees=true")
    if lerobot["robot"].get("max_relative_target") is not None:
        raise ValueError("max_relative_target must be null so stored and sent actions match")
    if list(recording.get("joint_feature_names", [])) != JOINT_FEATURE_NAMES:
        raise ValueError("recording.joint_feature_names must use the canonical SO101 order")
    episodes = expand_episode_metadata(payload)
    if sorted(episodes) != list(range(len(episodes))):
        raise ValueError("planned episode ids must be contiguous and start at zero")

    profile_path = Path(str(dataset["calibration_profile"]))
    if not profile_path.is_absolute():
        profile_path = REPO_ROOT / profile_path
    profile_yaml = profile_path / "profile.yaml"
    if profile_yaml.is_file():
        profile = yaml.safe_load(profile_yaml.read_text(encoding="utf-8")) or {}
        hardware = profile.get("hardware", {})
        cameras = lerobot["robot"].get("cameras", {})
        for name in ("top", "wrist"):
            expected = hardware.get(f"{name}_camera", {})
            actual = cameras.get(name, {})
            for profile_key, config_key in (
                ("device", "index_or_path"),
                ("width", "width"),
                ("height", "height"),
            ):
                if str(expected.get(profile_key)) != str(actual.get(config_key)):
                    raise ValueError(
                        f"{name} camera {config_key} differs from calibration profile"
                    )
    return payload


def build_lerobot_config(config: dict[str, Any], instruction: str) -> dict[str, Any]:
    """Return a pure config accepted by the official ``lerobot-record`` CLI."""
    payload = deepcopy(config["lerobot"])
    # LeRobot's config rejects motor_models; the recording shim installs that motor bus itself.
    payload["robot"].pop("motor_models", None)
    payload["dataset"]["repo_id"] = str(config["dataset"]["repo_id"])
    payload["dataset"]["root"] = str(config["dataset"]["root"])
    payload["dataset"]["single_task"] = str(instruction)
    return payload


def expand_episode_metadata(manifest: dict[str, Any]) -> dict[int, dict[str, Any]]:
    episodes: dict[int, dict[str, Any]] = {}
    for batch_index, batch in enumerate(manifest.get("batches", [])):
        if not isinstance(batch, dict):
            raise ValueError(f"batches[{batch_index}] must be a mapping")
        episode_range = batch.get("episodes")
        if not isinstance(episode_range, list) or len(episode_range) != 2:
            raise ValueError(f"batches[{batch_index}].episodes must be [first, last]")
        first, last = (int(value) for value in episode_range)
        if first < 0 or last < first:
            raise ValueError(f"Invalid episode range in batches[{batch_index}]: {episode_range}")
        purpose = str(batch.get("purpose", ""))
        if purpose not in ALLOWED_PURPOSES:
            raise ValueError(f"Invalid purpose in batches[{batch_index}]: {purpose!r}")
        required = (
            "retrieval_group",
            "task_id",
            "instruction",
            "object",
            "object_prompt",
            "target",
            "target_prompt",
            "scene_cell",
            "successful",
        )
        missing = [key for key in required if key not in batch]
        if missing:
            raise ValueError(f"batches[{batch_index}] is missing {missing}")
        for episode_index in range(first, last + 1):
            if episode_index in episodes:
                raise ValueError(f"Episode {episode_index} appears in multiple manifest batches")
            episodes[episode_index] = {
                **batch,
                "episode_index": episode_index,
                "batch_index": batch_index,
            }
    if not episodes:
        raise ValueError("Collection manifest contains no episodes")
    return episodes


def expected_camera_features(config: dict[str, Any]) -> dict[str, tuple[int, int, int]]:
    cameras = config["lerobot"]["robot"].get("cameras", {})
    expected: dict[str, tuple[int, int, int]] = {}
    for name in ("top", "wrist"):
        camera = cameras.get(name, {})
        expected[f"observation.images.{name}"] = (
            int(camera.get("height", 0)),
            int(camera.get("width", 0)),
            3,
        )
    return expected
