"""Merge SO101 HDF5 exports into one root, renumbering episodes and optionally rewriting actions.

Episodes are renumbered in source order and the mapping goes into the manifest. With
``--action-space delta`` each frame stores a 10-step chunk anchored on its measured state, and
the last nine frames, which start no full chunk, are dropped:

    arm_delta[t,h] = action[t+h,:5] - qpos[t,:5]
    gripper[t,h] = action[t+h,5]

    python -m real_robot.openvla_oft.merge_so101_exports \\
      --source <export A> [--source <export B> ...] \\
      --dest <merged root> --action-space delta
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import h5py
import numpy as np

from ..so101 import sha256_file

ACTION_SPACES = ("absolute", "delta")
ACTION_CHUNK_SIZE = 10


def _verify_source(root: Path) -> tuple[dict, list[dict]]:
    """Read a source manifest and check every file still hashes to what it claims."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    episodes = manifest.get("episodes", [])
    if not episodes:
        raise SystemExit(f"{root} declares no episodes")
    for record in episodes:
        path = root / record["path"]
        if not path.is_file():
            raise SystemExit(f"missing: {path}")
        if sha256_file(path) != record.get("sha256"):
            raise SystemExit(f"checksum mismatch, refusing to merge stale data: {path}")
    return manifest, episodes


def _rewrite(src: Path, dst: Path, action_space: str) -> dict:
    """Copy one episode, converting the action array if asked."""
    shutil.copyfile(src, dst)
    with h5py.File(dst, "r+") as handle:
        actions = np.asarray(handle["action"], np.float64)
        states = np.asarray(handle["observations/qpos"], np.float64)
        if actions.shape != states.shape:
            raise SystemExit(f"{src}: action {actions.shape} vs qpos {states.shape}")
        if action_space == "delta":
            sample_count = len(actions) - ACTION_CHUNK_SIZE + 1
            if sample_count < 1:
                raise SystemExit(
                    f"{src}: delta export requires at least {ACTION_CHUNK_SIZE} frames"
                )
            absolute_chunks = np.stack(
                [actions[index : index + ACTION_CHUNK_SIZE] for index in range(sample_count)]
            )
            converted = absolute_chunks.copy()
            converted[:, :, :-1] -= states[:sample_count, None, :-1]
            converted = converted.astype(np.float32)
            # Prove the transform is invertible before replacing the source arrays.
            reconstructed = converted.astype(np.float64)
            reconstructed[:, :, :-1] += states[:sample_count, None, :-1]
            if not np.allclose(reconstructed, absolute_chunks, atol=1e-5):
                raise SystemExit(f"{src}: anchored-delta oracle reconstruction failed")
            top = np.asarray(handle["observations/images/top"][:sample_count])
            wrist = np.asarray(handle["observations/images/wrist"][:sample_count])
            del handle["action"]
            handle.create_dataset("action", data=converted)
            del handle["observations/qpos"]
            handle["observations"].create_dataset(
                "qpos",
                data=states[:sample_count].astype(np.float32),
                compression="gzip",
                compression_opts=4,
            )
            del handle["observations/images/top"]
            handle["observations/images"].create_dataset(
                "top", data=top, compression="gzip", compression_opts=4
            )
            del handle["observations/images/wrist"]
            handle["observations/images"].create_dataset(
                "wrist", data=wrist, compression="gzip", compression_opts=4
            )
            handle.attrs["action_space"] = "delta"
            handle.attrs["action_semantics"] = (
                "chunk_anchor_arm_delta_absolute_gripper_degrees"
            )
            handle.attrs["delta_reference"] = (
                "arm: action[t+h]-qpos[t]; gripper: absolute action[t+h]"
            )
        else:
            handle.attrs["action_space"] = "absolute"
        summary = np.abs(np.asarray(handle["action"], np.float64)).reshape(-1, 6)
        return {
            "frames": int(len(handle["action"])),
            "abs_action_median_deg": [round(float(v), 4) for v in np.median(summary, axis=0)],
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True, type=Path,
                        help="an exported HDF5 root with a manifest; repeatable, order is kept")
    parser.add_argument("--dest", required=True, type=Path)
    parser.add_argument("--action-space", default="absolute", choices=ACTION_SPACES)
    parser.add_argument("--force", action="store_true", help="overwrite an existing destination")
    args = parser.parse_args()

    if args.dest.exists():
        if not args.force:
            raise SystemExit(f"{args.dest} exists; pass --force to replace it")
        shutil.rmtree(args.dest)

    verified = [(root, *_verify_source(root)) for root in args.source]
    base_header = verified[0][1]
    # All sources must train on one target container; a missing key means the black plate.
    targets = {str(header.get("training_target", "black_plate")) for _, header, _ in verified}
    if len(targets) != 1:
        raise SystemExit(f"sources train on different target containers: {sorted(targets)}")
    sources = [(root, records) for root, _, records in verified]
    for split in ("train", "val"):
        (args.dest / split).mkdir(parents=True, exist_ok=True)

    # Keep the whole source record: the RLDS builder checks its target and instruction fields.
    episodes, mapping, next_id = [], [], 0
    for root, records in sources:
        for record in sorted(records, key=lambda r: r["path"]):
            split = record.get("split")
            if split not in ("train", "val"):
                raise SystemExit(f"episode without a train/val split in {root}: {record}")
            relative = f"{split}/episode_{next_id:06d}.hdf5"
            stats = _rewrite(root / record["path"], args.dest / relative, args.action_space)
            merged = dict(record)
            merged.update({
                "episode_index": next_id,
                "path": relative,
                "sha256": sha256_file(args.dest / relative),
                "source_root": root.name,
                "source_episode_index": record.get("episode_index"),
                "source_path": record["path"],
                **stats,
            })
            episodes.append(merged)
            mapping.append({"new": next_id, "source": f"{root.name}:{record['path']}"})
            next_id += 1

    counts = {s: sum(1 for e in episodes if e["split"] == s) for s in ("train", "val")}
    # The first source's header, with action_semantics redefined for delta labels.
    header = dict(base_header)
    header.pop("episodes", None)
    if args.action_space == "delta":
        header["action_semantics"] = (
            "SO101 10-step chunk: the five arm joints are action[t+h]-qpos[t] in degrees "
            "and gripper is the absolute width target. Every arm horizon shares one query-state "
            "anchor."
        )
    manifest = {
        **header,
        "action_space": args.action_space,
        "delta_reference": (
            "arm: action[t+h]-qpos[t]; gripper: absolute action[t+h]"
                            if args.action_space == "delta" else None),
        "action_chunk_size": ACTION_CHUNK_SIZE if args.action_space == "delta" else None,
        "sources": [str(root) for root, _ in sources],
        "source_manifests_sha256": [sha256_file(root / "manifest.json") for root, _ in sources],
        "episodes": episodes,
        "episode_mapping": mapping,
        "counts": counts,
    }
    (args.dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"dest": str(args.dest), "action_space": args.action_space,
                      "episodes": len(episodes), **counts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
