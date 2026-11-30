"""Load one SO101 trajectory through OpenVLA-OFT's actual RLDS pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def expected_instruction_phrase(rlds_root: Path, dataset_name: str, version: str = "2.0.0") -> str:
    """Instruction phrase of the source manifest's ``training_target`` (black plate if absent)."""
    source = rlds_root / dataset_name / version / "source_manifest.json"
    manifest = json.loads(source.read_text(encoding="utf-8")) if source.is_file() else {}
    return str(manifest.get("training_target", "black_plate")).replace("_", " ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openvla-oft-root", required=True, type=Path)
    parser.add_argument("--rlds-root", required=True, type=Path)
    parser.add_argument("--dataset-name", default="so101_raag_pick_place")
    parser.add_argument("--chunk-size", type=int, default=10)
    args = parser.parse_args()

    oft_root = args.openvla_oft_root.resolve()
    sys.path.insert(0, str(oft_root))

    # constants.py picks the embodiment from argv, which contains "so101" here.
    from prismatic.vla.constants import (  # pylint: disable=import-outside-toplevel
        ACTION_DIM,
        ACTION_PROPRIO_NORMALIZATION_TYPE,
        NUM_ACTIONS_CHUNK,
        PROPRIO_DIM,
    )
    from prismatic.vla.datasets.rlds.dataset import (  # pylint: disable=import-outside-toplevel
        make_single_dataset,
    )
    from prismatic.vla.datasets.rlds.oxe.materialize import (  # pylint: disable=import-outside-toplevel
        get_oxe_dataset_kwargs_and_weights,
    )

    constants = {
        "action_dim": ACTION_DIM,
        "proprio_dim": PROPRIO_DIM,
        "chunk_size": NUM_ACTIONS_CHUNK,
        "normalization": str(ACTION_PROPRIO_NORMALIZATION_TYPE),
    }
    expected = {"action_dim": 6, "proprio_dim": 6, "chunk_size": args.chunk_size}
    for key, value in expected.items():
        if constants[key] != value:
            raise ValueError(f"SO101 constant {key}={constants[key]}, expected {value}")
    if "BOUNDS_Q99" not in constants["normalization"].upper():
        raise ValueError(f"SO101 anchored chunks require BOUNDS_Q99 normalization: {constants}")

    kwargs_list, weights = get_oxe_dataset_kwargs_and_weights(
        args.rlds_root.resolve(),
        [(args.dataset_name, 1.0)],
        load_camera_views=("primary", "wrist"),
        load_depth=False,
        load_proprio=True,
        load_language=True,
        action_proprio_normalization_type=ACTION_PROPRIO_NORMALIZATION_TYPE,
    )
    if len(kwargs_list) != 1 or weights != [1.0]:
        raise RuntimeError("SO101 dataset was skipped by the official OXE materializer")
    dataset, trajectories, statistics = make_single_dataset(
        kwargs_list[0],
        train=True,
        traj_transform_kwargs={
            "window_size": 1,
            # Every SO101 RLDS sample stores one complete anchored chunk.
            "future_action_window_size": 0,
            "skip_unlabeled": True,
            "goal_relabeling_strategy": "uniform",
        },
        frame_transform_kwargs={"resize_size": (224, 224), "num_parallel_calls": 1},
    )
    try:
        trajectory = next(dataset.take(1).as_numpy_iterator())
    except StopIteration as exc:
        raise RuntimeError("OpenVLA-OFT produced no SO101 training trajectories") from exc

    action = np.asarray(trajectory["action"])
    observation = trajectory["observation"]
    required_observations = {"image_primary", "image_wrist", "proprio"}
    missing = required_observations - set(observation)
    if missing:
        raise ValueError(f"OpenVLA-OFT trajectory is missing observations: {sorted(missing)}")
    if action.shape[-2:] != (args.chunk_size, 6):
        raise ValueError(f"action chunks have shape {action.shape}, expected [..., {args.chunk_size}, 6]")
    if np.asarray(observation["proprio"]).shape[-1] != 6:
        raise ValueError(f"proprio has shape {np.asarray(observation['proprio']).shape}")
    if not np.all(np.isfinite(action)):
        raise ValueError("normalized actions contain non-finite values")
    if float(np.max(np.abs(action))) > 1.0001:
        raise ValueError("BOUNDS_Q99-normalized actions escaped [-1, 1]")
    language = np.asarray(trajectory["task"]["language_instruction"]).reshape(-1)
    language_values = {
        value.decode("utf-8", errors="replace")
        if isinstance(value, bytes)
        else str(value)
        for value in language.tolist()
    }
    if len(language_values) != 1:
        raise ValueError(f"trajectory has inconsistent language: {sorted(language_values)}")
    language_text = next(iter(language_values))
    phrase = expected_instruction_phrase(args.rlds_root.resolve(), args.dataset_name)
    if phrase not in language_text.lower():
        raise ValueError(f"unexpected language instruction for a {phrase} set: {language_text!r}")

    report = {
        "status": "pass",
        "constants": constants,
        "num_train_trajectories": int(trajectories),
        "num_transitions": int(statistics["num_transitions"]),
        "sample_action_shape": list(action.shape),
        "sample_proprio_shape": list(np.asarray(observation["proprio"]).shape),
        "sample_primary_shape": list(np.asarray(observation["image_primary"]).shape),
        "sample_wrist_shape": list(np.asarray(observation["image_wrist"]).shape),
        "sample_instruction": language_text,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
