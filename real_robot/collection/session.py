"""Per-episode guidance and immutable collection provenance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from .config import REPO_ROOT

CONTRACT_FILENAME = "collection_contract.json"

# Target display names and placement hints used only in operator prompts.
TARGET_NAMES = {
    "black_plate": "black rectangular plate",
    "white_plate": "white plate",
}
SCENE_GUIDANCE = {
    "left_to_right": "Object left of the plate; carry it from left to right.",
    "right_to_left": "Object right of the plate; carry it from right to left.",
    "near_to_far": "Object nearer the robot base; carry it from near to far.",
    "far_to_near": "Object farther from the robot base; carry it from far to near.",
}


def _target_name(value: object) -> str:
    text = str(value)
    return TARGET_NAMES.get(text, text)


def episode_change_summary(
    previous: dict[str, Any] | None, current: dict[str, Any]
) -> str:
    """Describe only collection-relevant changes from the previous episode."""
    if previous is None:
        return "Versus the previous episode: this is the first of the session."

    changes: list[str] = []
    if previous["object"] != current["object"]:
        changes.append(
            f"object {previous['object']} → {current['object']}"
        )
    if previous["target"] != current["target"]:
        changes.append(
            f"target {_target_name(previous['target'])} → {_target_name(current['target'])}"
        )
    if previous["scene_cell"] != current["scene_cell"]:
        changes.append(f"placement {previous['scene_cell']} → {current['scene_cell']}")
    if previous["instruction"] != current["instruction"]:
        changes.append("instruction changed")
    if not changes:
        return "Versus the previous episode: same task, object and placement; re-randomize the scene."
    return "Changed from the previous episode: " + "; ".join(changes) + "."


def episode_guidance(
    metadata: dict[str, Any],
    dataset_root: Path,
    previous: dict[str, Any] | None = None,
) -> str:
    """Build the concise prompt shown before an episode is allowed to start."""
    scene_cell = str(metadata["scene_cell"])
    scene_text = SCENE_GUIDANCE.get(scene_cell, f"Arrange the scene as {scene_cell}.")
    return "\n".join(
        [
            "=" * 72,
            f"Next episode {int(metadata['episode_index'])}",
            episode_change_summary(previous, metadata),
            f"Task: {metadata['instruction']}",
            f"Move only: {metadata['object']}; target: {_target_name(metadata['target'])}",
            f"Placement [{scene_cell}]: {scene_text}",
            "Press Enter once the scene is set; start only after START Recording appears.",
            "Success: right arrow key saves; failure: left arrow key re-records.",
            f"Saving to: {dataset_root}",
            "=" * 72,
        ]
    )


def _sha256_files(paths: list[Path], urdf_newline: bytes | None = None) -> str:
    digest = hashlib.sha256()
    for path in sorted({item.resolve() for item in paths if item.is_file()}):
        try:
            identity = path.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            identity = path.name
        digest.update(identity.encode("utf-8"))
        content = path.read_bytes()
        if urdf_newline is not None and path.suffix == ".urdf":
            content = content.replace(b"\r\n", b"\n").replace(b"\n", urdf_newline)
        digest.update(content)
    return digest.hexdigest()


def _portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def calibration_profile_fingerprint(profile_dir: Path, urdf_newline: bytes | None = None) -> str:
    """Fingerprint geometry inputs while excluding raw/diagnostic outputs.

    ``urdf_newline`` reads the URDF, which git may check out with either, with these line endings instead of its own.
    """
    profile_dir = profile_dir.resolve()
    paths = [profile_dir / "profile.yaml"]
    for relative in ("configs", "final", "motor"):
        folder = profile_dir / relative
        if folder.is_dir():
            paths.extend(path for path in folder.rglob("*") if path.is_file())
    profile_path = profile_dir / "profile.yaml"
    if profile_path.is_file():
        profile = yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}
        urdf = Path(str(profile.get("hardware", {}).get("urdf", "")))
        if not urdf.is_absolute():
            urdf = REPO_ROOT / urdf
        paths.append(urdf)
    return _sha256_files(paths, urdf_newline)


def build_collection_contract(
    config: dict[str, Any], config_path: Path, episodes: dict[int, dict[str, Any]]
) -> dict[str, Any]:
    """Freeze the plan, hardware schema, and calibration identity used by data."""
    profile_dir = Path(str(config["dataset"]["calibration_profile"]))
    if not profile_dir.is_absolute():
        profile_dir = REPO_ROOT / profile_dir
    payload = {
        "schema_version": 1,
        "dataset_id": config["dataset"]["dataset_id"],
        "repo_id": config["dataset"]["repo_id"],
        "source_config": _portable_path(config_path),
        "calibration_profile": str(config["dataset"]["calibration_profile"]),
        "calibration_profile_sha256": calibration_profile_fingerprint(profile_dir),
        "config_snapshot": config,
        "episodes": [episodes[index] for index in sorted(episodes)],
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    payload["contract_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def build_recorded_collection_contract(
    dataset_root: Path, config: dict[str, Any], config_path: Path, episodes: dict[int, dict[str, Any]]
) -> dict[str, Any]:
    """Include the recording machine's optional device inventory when auditing archived data."""
    recorded = dataset_root / CONTRACT_FILENAME
    if recorded.is_file() and "detected_devices" not in config:
        try:
            archived = json.loads(recorded.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            archived = {}
        snapshot = archived.get("config_snapshot") if isinstance(archived, dict) else None
        if isinstance(snapshot, dict) and isinstance(snapshot.get("detected_devices"), dict):
            config = {**config, "detected_devices": snapshot["detected_devices"]}
    return build_collection_contract(config, config_path, episodes)


def write_or_validate_contract(dataset_root: Path, contract: dict[str, Any]) -> Path:
    """Atomically create the contract, or reject a changed plan on resume."""
    destination = dataset_root.resolve() / CONTRACT_FILENAME
    if destination.is_file():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if existing != contract:
            raise RuntimeError(
                f"Collection contract changed since the first episode: {destination}"
            )
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(contract, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    temporary.replace(destination)
    _note_recording(contract, dataset_root.resolve())
    return destination


def _note_recording(contract: dict[str, Any], dataset_root: Path) -> None:
    """Note the recording in its calibration profile, which real_robot.scripts.calibrate then no longer changes."""
    profile = REPO_ROOT / str(contract.get("calibration_profile", ""))
    if contract.get("calibration_profile") and (profile / "profile.yaml").is_file():
        with (profile / "recordings.txt").open("a", encoding="utf-8") as stream:
            stream.write(dataset_root.as_posix() + "\n")


def collection_contract_errors(
    dataset_root: Path, expected: dict[str, Any]
) -> list[str]:
    """Return immutable-contract errors for an existing collection."""
    destination = dataset_root.resolve() / CONTRACT_FILENAME
    if not destination.is_file():
        return [f"missing immutable collection contract: {destination}"]
    try:
        existing = json.loads(destination.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot read collection contract {destination}: {exc}"]
    if existing != expected:
        return [
            "collection contract does not match the current task/hardware/calibration config"
        ]
    return []


class EpisodeSessionGuide:
    """Drive prompts and task labels for one persistent LeRobot process."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.dataset_root = Path(str(payload["dataset_root"]))
        self.contract = dict(payload["collection_contract"])
        self.episodes = {
            int(key): dict(value) for key, value in payload["episodes"].items()
        }
        self._initial_confirmation_pending = not bool(
            payload.get("skip_initial_confirmation", False)
        )

    @property
    def initial_confirmation_pending(self) -> bool:
        return self._initial_confirmation_pending

    def confirm_initial_start(self) -> None:
        self._initial_confirmation_pending = False

    def prepare_recording(self, dataset: object) -> str:
        """Return the exact instruction that must be stored for this episode."""
        episode_index = int(getattr(dataset, "num_episodes"))
        if episode_index not in self.episodes:
            raise RuntimeError(f"No collection metadata for episode {episode_index}")
        return str(self.episodes[episode_index]["instruction"])

    def is_last(self, episode_index: int) -> bool:
        """It is the last episode of this session: the arms then disconnect."""
        return episode_index + 1 not in self.episodes

    def episode_committed(self, episode_index: int, dataset: object) -> None:
        del dataset
        write_or_validate_contract(self.dataset_root, self.contract)

    def reset_prompt(self, dataset: object, rerecord: bool) -> str:
        episode_index = int(getattr(dataset, "num_episodes"))
        if rerecord:
            current = self.episodes[episode_index]
            return "\n".join(
                [
                    f"Episode {episode_index} was not saved; recording it again.",
                    episode_guidance(current, self.dataset_root, previous=current),
                ]
            )
        current = self.episodes.get(episode_index)
        if current is None:
            return "All planned episodes are saved."
        previous = self.episodes.get(episode_index - 1)
        return episode_guidance(current, self.dataset_root, previous=previous)
