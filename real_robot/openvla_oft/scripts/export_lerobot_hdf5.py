"""Export an audited LeRobot SO101 recording as OpenVLA-OFT HDF5 episodes plus a manifest.

    python -m real_robot.openvla_oft.scripts.export_lerobot_hdf5 \\
      --collection-config <name or YAML> --output <export root> [--episodes 0-29]

Run in the `lerobot` environment. The recording must pass the strict collection audit and match
its collection contract; every episode is written with absolute joint actions, images resized
to ``--image-size`` and a SHA-256 in ``manifest.json``. ``merge_so101_exports`` turns an export
into the anchored-delta form the RLDS builder reads.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from ...collection.audit import audit_dataset
from ...collection.config import (
    DEFAULT_COLLECTION_CONFIG,
    JOINT_FEATURE_NAMES,
    expand_episode_metadata,
    load_collection_config,
    resolve_collection_config,
)
from ...collection.images import image_to_uint8_hwc
from ...collection.session import (
    REPO_ROOT,
    build_recorded_collection_contract,
    collection_contract_errors,
)
from ...so101 import sha256_file


def _as_numpy_1d(value: object, name: str, expected_dim: int = 6) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if array.shape != (expected_dim,):
        raise ValueError(f"{name} must have shape ({expected_dim},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def _episode_indices(dataset) -> dict[int, list[int]]:
    column = dataset.hf_dataset["episode_index"]
    groups: dict[int, list[int]] = {}
    for row_index, episode_index in enumerate(column):
        if hasattr(episode_index, "item"):
            episode_index = episode_index.item()
        groups.setdefault(int(episode_index), []).append(row_index)
    return groups


def _write_episode(
    dataset,
    indices: list[int],
    output: Path,
    episode_index: int,
    metadata: dict[str, object],
    image_size: int,
) -> None:
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("Install h5py in the lerobot environment: pip install h5py") from exc

    top_images: list[np.ndarray] = []
    wrist_images: list[np.ndarray] = []
    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    tasks: list[str] = []
    for index in indices:
        frame = dataset[index]
        top_images.append(image_to_uint8_hwc(frame["observation.images.top"], image_size))
        wrist_images.append(image_to_uint8_hwc(frame["observation.images.wrist"], image_size))
        states.append(_as_numpy_1d(frame["observation.state"], "observation.state"))
        actions.append(_as_numpy_1d(frame["action"], "action"))
        tasks.append(str(frame.get("task", "")))
    instruction = str(metadata["instruction"])
    if not instruction:
        raise ValueError(f"No language instruction found for episode written to {output}")
    if any(task and task != instruction for task in tasks):
        raise ValueError(
            f"LeRobot task text differs from collection config for episode {episode_index}"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output, "w") as handle:
        handle.attrs["language_instruction"] = instruction
        handle.attrs["successful"] = True
        handle.attrs["source_episode_index"] = int(episode_index)
        for key in (
            "retrieval_group",
            "task_id",
            "object",
            "object_prompt",
            "target",
            "target_prompt",
            "scene_cell",
            "purpose",
        ):
            handle.attrs[key] = str(metadata[key])
        handle.create_dataset(
            "action", data=np.stack(actions), compression="gzip", compression_opts=4
        )
        observations = handle.create_group("observations")
        observations.create_dataset(
            "qpos", data=np.stack(states), compression="gzip", compression_opts=4
        )
        images = observations.create_group("images")
        images.create_dataset(
            "top", data=np.stack(top_images), compression="gzip", compression_opts=4
        )
        images.create_dataset(
            "wrist", data=np.stack(wrist_images), compression="gzip", compression_opts=4
        )


def _stratified_val_ids(
    episode_ids: list[int], metadata: dict[int, dict[str, object]], fraction: float, seed: int
) -> set[int]:
    if fraction == 0.0:
        return set()
    groups: dict[tuple[str, str], list[int]] = {}
    for episode_id in episode_ids:
        key = (
            str(metadata[episode_id]["task_id"]),
            str(metadata[episode_id]["scene_cell"]),
        )
        groups.setdefault(key, []).append(episode_id)
    rng = random.Random(seed)
    selected: set[int] = set()
    for task_id in sorted(groups):
        candidates = sorted(groups[task_id])
        rng.shuffle(candidates)
        count = 0 if len(candidates) < 2 else max(1, round(len(candidates) * fraction))
        count = min(count, max(0, len(candidates) - 1))
        selected.update(candidates[:count])
    return selected


def parse_episode_selection(text: str) -> list[int]:
    """``"0-29"`` or ``"0-9,12,15-20"`` -> sorted unique episode ids."""
    selected: set[int] = set()
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        first, _, last = part.partition("-")
        start, stop = int(first), int(last) if last else int(first)
        if start < 0 or stop < start:
            raise ValueError(f"Invalid episode range {part!r}")
        selected.update(range(start, stop + 1))
    if not selected:
        raise ValueError("--episodes selected no episode")
    return sorted(selected)


def training_target_of(metadata: list[dict[str, object]]) -> str:
    """The one target container all exported episodes share; raises ValueError otherwise."""
    targets = sorted({str(item["target"]) for item in metadata})
    if len(targets) != 1:
        raise ValueError(f"An export must train on one target container, got {targets}")
    return targets[0]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a LeRobot v3 SO101 dataset to OpenVLA-OFT HDF5 episodes."
    )
    parser.add_argument(
        "--collection-config",
        default=DEFAULT_COLLECTION_CONFIG,
        help="Collection config short name or YAML path.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=404)
    parser.add_argument(
        "--episodes",
        help=(
            "Export only these planned training episodes, e.g. 0-29 or 0-9,12. For a "
            "collection stopped before its plan was complete: every selected episode must "
            "be recorded and the recorded data must pass the audit; the selection and the "
            "recorded episodes left out are written into the manifest."
        ),
    )
    args = parser.parse_args()

    if not 0.0 <= args.val_fraction < 1.0:
        raise ValueError("--val-fraction must be in [0, 1)")
    selection = parse_episode_selection(args.episodes) if args.episodes else None
    try:
        from lerobot.datasets import LeRobotDataset
    except ImportError as exc:
        raise RuntimeError("Run this exporter in the conda 'lerobot' environment") from exc

    collection_config_path = resolve_collection_config(args.collection_config)
    collection_config = load_collection_config(collection_config_path)
    repo_id = str(collection_config["dataset"]["repo_id"])
    dataset_root = Path(str(collection_config["dataset"]["root"]))
    if not dataset_root.is_absolute():
        dataset_root = REPO_ROOT / dataset_root
    dataset_root = dataset_root.resolve()
    dataset = LeRobotDataset(
        repo_id,
        root=dataset_root,
        return_uint8=True,
        video_backend="pyav",
    )
    required = {"observation.images.top", "observation.images.wrist", "observation.state", "action"}
    missing = required - set(dataset.features)
    if missing:
        raise ValueError(f"Dataset is missing required SO101 OpenVLA features: {sorted(missing)}")
    for key in ("observation.state", "action"):
        if list(dataset.features[key].get("names", [])) != JOINT_FEATURE_NAMES:
            raise ValueError(f"{key} does not use the canonical SO101 joint order")

    episode_metadata = expand_episode_metadata(collection_config)

    expected_contract = build_recorded_collection_contract(
        dataset_root, collection_config, collection_config_path, episode_metadata
    )
    provenance_errors = collection_contract_errors(dataset_root, expected_contract)
    audit = audit_dataset(
        dataset,
        collection_config,
        # With --episodes, unrecorded planned episodes are allowed; recorded data must be valid.
        require_complete=selection is None,
        provenance_errors=provenance_errors,
    )
    ready = audit["recorded_data_valid"] if selection is not None else audit["training_ready"]
    if not ready:
        raise ValueError(
            "Dataset failed the strict pre-export audit: "
            + "; ".join(audit["errors"][:10])
        )

    groups = _episode_indices(dataset)
    undeclared = sorted(set(groups) - set(episode_metadata))
    if undeclared:
        raise ValueError(f"LeRobot dataset contains undeclared episodes: {undeclared}")
    episode_ids = sorted(
        episode_id
        for episode_id, metadata in episode_metadata.items()
        if metadata["purpose"] == "training_demo" and bool(metadata["successful"])
    )
    if selection is not None:
        not_training = sorted(set(selection) - set(episode_ids))
        if not_training:
            raise ValueError(
                f"--episodes names episodes the plan does not mark as successful "
                f"training demos: {not_training}"
            )
        episode_ids = list(selection)
    missing_oft = sorted(set(episode_ids) - set(groups))
    if missing_oft:
        raise ValueError(f"OFT collection is incomplete; missing episodes: {missing_oft}")
    training_target = training_target_of([episode_metadata[e] for e in episode_ids])
    val_ids = _stratified_val_ids(episode_ids, episode_metadata, args.val_fraction, args.seed)
    output_root = Path(args.output).resolve()
    if output_root.exists() and (not output_root.is_dir() or any(output_root.iterdir())):
        raise FileExistsError(f"Refusing to overwrite non-empty export directory: {output_root}")
    records = []
    for episode_id in episode_ids:
        split = "val" if episode_id in val_ids else "train"
        output = output_root / split / f"episode_{episode_id:06d}.hdf5"
        print(f"[{split}] episode {episode_id}: {len(groups[episode_id])} frames -> {output}")
        metadata = episode_metadata[episode_id]
        _write_episode(dataset, groups[episode_id], output, episode_id, metadata, args.image_size)
        records.append(
            {
                "episode_index": episode_id,
                "split": split,
                "frames": len(groups[episode_id]),
                "task_id": metadata["task_id"],
                "instruction": metadata["instruction"],
                "retrieval_group": metadata["retrieval_group"],
                "object": metadata["object"],
                "target": metadata["target"],
                "scene_cell": metadata["scene_cell"],
                "path": output.relative_to(output_root).as_posix(),
                "sha256": sha256_file(output),
            }
        )

    manifest = {
        "schema_version": 1,
        "source_repo_id": repo_id,
        "source_root": str(dataset_root),
        "source_collection_config": str(collection_config_path),
        "source_calibration_profile": collection_config["dataset"]["calibration_profile"],
        "source_collection_contract_sha256": expected_contract["contract_sha256"],
        "image_size": args.image_size,
        "fps": int(dataset.fps),
        "action_dim": 6,
        "proprio_dim": 6,
        "action_semantics": (
            "SO101 absolute joint target in degrees: shoulder_pan, shoulder_lift, "
            "elbow_flex, wrist_flex, wrist_roll, gripper"
        ),
        "proprio_semantics": "SO101 measured joint position in degrees in the same 6D order",
        "successful_episodes_only": True,
        "training_target": training_target,
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "episodes": records,
    }
    if selection is not None:
        manifest["episode_selection"] = {
            "requested": args.episodes,
            "exported": len(episode_ids),
            "recorded_but_not_exported": sorted(set(groups) - set(episode_ids)),
            "planned_but_not_recorded": sorted(set(episode_metadata) - set(groups)),
        }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Exported {len(records)} episodes: "
        f"{len(records) - len(val_ids)} train, {len(val_ids)} val"
    )


if __name__ == "__main__":
    main()
