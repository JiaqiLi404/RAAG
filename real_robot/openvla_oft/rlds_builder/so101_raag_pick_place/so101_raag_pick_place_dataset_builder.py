from __future__ import annotations

import glob
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterator

import h5py
import numpy as np
import tensorflow_datasets as tfds


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def training_target(manifest: dict[str, Any]) -> tuple[str, str]:
    """(target, instruction phrase) of the manifest's ``training_target``, black plate if absent."""
    target = str(manifest.get("training_target", "black_plate"))
    return target, target.replace("_", " ")


class So101RaagPickPlace(tfds.core.GeneratorBasedBuilder):
    """SO101 samples with precomputed 10-step chunk-anchor action targets."""

    VERSION = tfds.core.Version("2.0.0")
    RELEASE_NOTES = {
        "1.0.0": "Initial SO101 dual-camera absolute-joint dataset.",
        "2.0.0": "Ten-step query-state-anchored arm deltas with absolute gripper.",
    }

    def _info(self) -> tfds.core.DatasetInfo:
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict(
                {
                    "steps": tfds.features.Dataset(
                        {
                            "observation": tfds.features.FeaturesDict(
                                {
                                    "image": tfds.features.Image(
                                        shape=(256, 256, 3),
                                        dtype=np.uint8,
                                        encoding_format="jpeg",
                                    ),
                                    "wrist_image": tfds.features.Image(
                                        shape=(256, 256, 3),
                                        dtype=np.uint8,
                                        encoding_format="jpeg",
                                    ),
                                    "state": tfds.features.Tensor(shape=(6,), dtype=np.float32),
                                }
                            ),
                            "action": tfds.features.Tensor(shape=(10, 6), dtype=np.float32),
                            "discount": tfds.features.Scalar(dtype=np.float32),
                            "reward": tfds.features.Scalar(dtype=np.float32),
                            "is_first": tfds.features.Scalar(dtype=np.bool_),
                            "is_last": tfds.features.Scalar(dtype=np.bool_),
                            "is_terminal": tfds.features.Scalar(dtype=np.bool_),
                            "language_instruction": tfds.features.Text(),
                        }
                    ),
                    "episode_metadata": tfds.features.FeaturesDict({"file_path": tfds.features.Text()}),
                }
            )
        )

    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        del dl_manager
        root_value = os.environ.get("SO101_RAAG_HDF5_ROOT")
        if not root_value:
            raise RuntimeError("Set SO101_RAAG_HDF5_ROOT to the exported HDF5 directory")
        root = Path(root_value).resolve()
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing immutable HDF5 export manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_reference = (
            "arm: action[t+h]-qpos[t]; gripper: absolute action[t+h]"
        )
        if manifest.get("action_space") != "delta":
            raise ValueError("SO101 OFT v2 builder requires action_space='delta'")
        if manifest.get("delta_reference") != expected_reference:
            raise ValueError(
                "SO101 delta reference mismatch: "
                f"{manifest.get('delta_reference')!r} != {expected_reference!r}"
            )
        if int(manifest.get("action_chunk_size", 0)) != 10:
            raise ValueError("SO101 OFT v2 builder requires action_chunk_size=10")
        records = manifest.get("episodes", [])
        if not records:
            raise ValueError("HDF5 export manifest contains no episodes")
        target, phrase = training_target(manifest)
        self._instruction_phrase = phrase

        paths_by_split: dict[str, list[str]] = {"train": [], "val": []}
        for record in records:
            split = str(record.get("split"))
            if split not in paths_by_split:
                raise ValueError(f"Unsupported split in HDF5 manifest: {split!r}")
            if record.get("target") != target or phrase not in str(
                record.get("instruction", "")
            ).lower():
                raise ValueError(
                    f"Episode {record.get('episode_index')} violates the {target.replace('_', '-')} training contract"
                )
            path = (root / str(record["path"])).resolve()
            try:
                path.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"HDF5 path escapes export root: {path}") from exc
            if not path.is_file():
                raise FileNotFoundError(f"Manifest-declared HDF5 file is missing: {path}")
            digest = _sha256(path)
            if digest != record.get("sha256"):
                raise ValueError(f"HDF5 checksum mismatch: {path}")
            paths_by_split[split].append(str(path))

        for split, declared in paths_by_split.items():
            actual = sorted(glob.glob(str(root / split / "*.hdf5")))
            if sorted(declared) != actual:
                raise ValueError(
                    f"{split} HDF5 files differ from manifest; remove stale or undeclared files"
                )
            if not declared:
                raise ValueError(f"HDF5 export has an empty {split} split")
        return {
            "train": self._generate_examples(sorted(paths_by_split["train"])),
            "val": self._generate_examples(sorted(paths_by_split["val"])),
        }

    def _generate_examples(self, paths: list[str]) -> Iterator[tuple[str, dict[str, Any]]]:
        for path in paths:
            with h5py.File(path, "r") as handle:
                actions = np.asarray(handle["action"], dtype=np.float32)
                states = np.asarray(handle["observations/qpos"], dtype=np.float32)
                top = np.asarray(handle["observations/images/top"], dtype=np.uint8)
                wrist = np.asarray(handle["observations/images/wrist"], dtype=np.uint8)
                instruction = str(handle.attrs["language_instruction"])
            length = len(actions)
            if not (len(states) == len(top) == len(wrist) == length):
                raise ValueError(f"Mismatched trajectory lengths in {path}")
            if actions.shape != (length, 10, 6) or states.shape != (length, 6):
                raise ValueError(f"Expected (T,10,6) action and (T,6) state arrays in {path}")
            if not np.all(np.isfinite(actions)) or not np.all(np.isfinite(states)):
                raise ValueError(f"Non-finite SO101 state/action values in {path}")
            if self._instruction_phrase not in instruction.lower():
                raise ValueError(f"Unexpected training instruction in {path}: {instruction!r}")
            steps = []
            for index in range(length):
                final = index == length - 1
                steps.append(
                    {
                        "observation": {"image": top[index], "wrist_image": wrist[index], "state": states[index]},
                        "action": actions[index],
                        "discount": np.float32(1.0),
                        "reward": np.float32(final),
                        "is_first": index == 0,
                        "is_last": final,
                        "is_terminal": final,
                        "language_instruction": instruction,
                    }
                )
            yield path, {"steps": steps, "episode_metadata": {"file_path": path}}
