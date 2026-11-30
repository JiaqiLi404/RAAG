"""Rewrite the SO101 LeRobot v3.0 recording as the v2.1 image-backed dataset openpi reads.

    python -m real_robot.openpi.convert_v3_to_v21 --verify      (--src / --dst: SO101_LEROBOT / SO101_LEROBOT_V21)

The validation split of the absolute-target HDF5 export (SO101_HDF5_ABS, `--split-from`) is left out,
as the probe replays it: openpi has no validation split of its own.

openpi's pinned lerobot opens only v2.1 and its local parquet reader refuses video-backed
datasets, so each episode becomes one parquet with its frames as PNGs squashed to 256x256
(`--image-size`), like the HDF5 export OpenVLA-OFT trains from. Statistics come from lerobot's
own functions; run this with the interpreter that will train.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
from pathlib import Path

import numpy as np

CHUNK = 0  # a v2.1 chunk holds 1000 episodes: everything lands in chunk-000
IMAGE_SIZE = 256


def _resize(frame: np.ndarray, size: int) -> np.ndarray:
    """Squash to size x size, the same way the HDF5 export does it."""
    from real_robot.collection.images import image_to_uint8_hwc

    return image_to_uint8_hwc(frame, size)


def _png_bytes(frame: np.ndarray) -> dict:
    """The struct the local parquet reader expects: {"bytes": ..., "path": ...}."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="PNG")
    return {"bytes": buffer.getvalue(), "path": None}


def _image_stats(frames: np.ndarray) -> dict:
    """Per-episode image statistics, by lerobot's own sampling and reduction."""
    from lerobot.common.datasets.compute_stats import (
        auto_downsample_height_width,
        get_feature_stats,
        sample_indices,
    )

    indices = sample_indices(len(frames))
    sampled = None
    for position, index in enumerate(indices):
        image = np.transpose(frames[index], (2, 0, 1))       # HWC -> CHW, as lerobot loads it
        image = auto_downsample_height_width(image)
        if sampled is None:
            sampled = np.empty((len(indices), *image.shape), dtype=np.uint8)
        sampled[position] = image
    stats = get_feature_stats(sampled, axis=(0, 2, 3), keepdims=True)
    return {k: v if k == "count" else np.squeeze(v / 255.0, axis=0) for k, v in stats.items()}


def convert(src: Path, dst: Path, *, size: int = IMAGE_SIZE, limit: int | None = None,
    exclude: set[int] | None = None,) -> dict:
    """Write the v2.1 dataset to dst, replacing anything there, and return its info.json."""
    import pandas as pd
    from lerobot.common.datasets.compute_stats import get_feature_stats

    from real_robot.perception.lerobot_frames import (
        LeRobotFrameTable,
        LeRobotVideoIndex,
    )

    info = json.loads((src / "meta" / "info.json").read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v3.0":
        raise ValueError(f"expected a v3.0 recording, found {info.get('codebase_version')!r}")
    features = dict(info["features"])
    cameras = [k for k, v in features.items() if v["dtype"] == "video"]
    if not cameras:
        raise ValueError("no video features to convert")

    table = LeRobotFrameTable(src)
    indexes = {camera: LeRobotVideoIndex(src, camera=camera) for camera in cameras}
    episodes = sorted(indexes[cameras[0]].episode_indices)
    if exclude:
        missing = sorted(set(exclude) - set(episodes))
        if missing:
            raise ValueError(f"asked to exclude episodes that are not in the recording: {missing}")
        episodes = [e for e in episodes if e not in set(exclude)]
        print(f"[convert] holding out {sorted(exclude)}; converting {len(episodes)} episodes")
    if limit:
        episodes = episodes[:limit]

    if dst.exists():
        shutil.rmtree(dst)
    (dst / "meta").mkdir(parents=True)

    tasks = pd.read_parquet(src / "meta" / "tasks.parquet").reset_index()
    task_to_index = dict(zip(tasks["task"], tasks["task_index"]))
    with (dst / "meta" / "tasks.jsonl").open("w", encoding="utf-8") as handle:
        for task, index in sorted(task_to_index.items(), key=lambda kv: kv[1]):
            handle.write(json.dumps({"task_index": int(index), "task": task}) + "\n")

    frame_source = pd.concat(
        [pd.read_parquet(p) for p in sorted((src / "data").glob("*/*.parquet"))],
        ignore_index=True,
    )

    episode_lines, stats_lines, total_frames = [], [], 0
    for episode in episodes:
        rows = (frame_source[frame_source["episode_index"] == episode]
                .sort_values("frame_index").reset_index(drop=True))
        length = len(rows)
        meta = table.episode(episode)
        episode_stats: dict = {}

        for camera in cameras:
            frames = np.stack([_resize(f, size) for f in indexes[camera].frames(episode)])
            if len(frames) != length:
                raise RuntimeError(
                    f"episode {episode}: {len(frames)} frames in {camera} but {length} rows"
                )
            rows[camera] = [_png_bytes(f) for f in frames]
            episode_stats[camera] = _image_stats(frames)
            frames = None

        parquet = dst / f"data/chunk-{CHUNK:03d}/episode_{episode:06d}.parquet"
        parquet.parent.mkdir(parents=True, exist_ok=True)
        rows.to_parquet(parquet, index=False)

        for key, spec in features.items():
            if key in cameras or spec["dtype"] == "string":
                continue
            column = np.asarray([np.asarray(v, np.float32).reshape(-1) for v in rows[key]])
            episode_stats[key] = get_feature_stats(column, axis=0, keepdims=column.ndim == 1)

        episode_lines.append({
            "episode_index": int(episode),
            "tasks": [meta["task"]],
            "length": int(length),
        })
        stats_lines.append({"episode_index": int(episode), "stats": episode_stats})
        total_frames += length
        print(f"[convert] ep{episode:>3} {length:>4} frames -> {parquet.name} "
              f"({parquet.stat().st_size / 1e6:.1f} MB)", flush=True)

    with (dst / "meta" / "episodes.jsonl").open("w", encoding="utf-8") as handle:
        for line in episode_lines:
            handle.write(json.dumps(line) + "\n")

    def _plain(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, dict):
            return {k: _plain(v) for k, v in value.items()}
        return value

    with (dst / "meta" / "episodes_stats.jsonl").open("w", encoding="utf-8") as handle:
        for line in stats_lines:
            handle.write(json.dumps({"episode_index": line["episode_index"],
                                     "stats": _plain(line["stats"])}) + "\n")

    for camera in cameras:
        features[camera] = {
            "dtype": "image",  # not "video": openpi's local reader refuses video-backed datasets
            "shape": [size, size, 3],
            "names": ["height", "width", "channel"],
        }
    out_info = dict(info)
    out_info.update({
        "codebase_version": "v2.1",
        "features": features,
        "total_episodes": len(episode_lines),
        "total_frames": total_frames,
        "total_tasks": len(task_to_index),
        "total_videos": 0,
        "total_chunks": 1,
        "chunks_size": 1000,
        "splits": {"train": f"0:{len(episode_lines)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": None,
    })
    for key in ("data_files_size_in_mb", "video_files_size_in_mb"):
        out_info.pop(key, None)
    (dst / "meta" / "info.json").write_text(json.dumps(out_info, indent=4), encoding="utf-8")

    print(f"[convert] {len(episode_lines)} episodes, {total_frames} frames -> {dst}", flush=True)
    return out_info


def verify(root: Path, action_horizon: int = 10) -> None:
    """Load the dataset with openpi's training reader and print one sample's keys and shapes."""
    from openpi.training.data_loader import LocalParquetLeRobotDataset

    dataset = LocalParquetLeRobotDataset(
        "so101_raag_pick_place", root,
        action_horizon=action_horizon, action_sequence_keys=("action",),
    )
    print(f"[verify] {len(dataset)} frames, {len(dataset.meta.episodes)} episodes")
    print(f"[verify] video_keys={dataset.meta.video_keys} (must be empty)")
    sample = dataset[0]
    for key in sorted(sample):
        value = sample[key]
        shape = tuple(value.shape) if hasattr(value, "shape") else value
        print(f"   {key:<28} {shape}")


def main() -> int:
    from raag import paths
    from real_robot.openpi import val_split

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, help="v3.0 recording root (default: SO101_LEROBOT)")
    parser.add_argument("--dst", type=Path, help="v2.1 output root (default: SO101_LEROBOT_V21)")
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--limit", type=int, default=0, help="convert only the first N episodes")
    parser.add_argument("--split-from", type=Path,
                        help="the export whose val split is left out (default: SO101_HDF5_ABS)")
    parser.add_argument("--exclude-episodes", default="",
                        help="comma-separated episodes to leave out instead of the val split; none: keep all")
    parser.add_argument("--verify", action="store_true",
                        help="open the result through openpi's own reader before declaring success")
    args = parser.parse_args()

    src = args.src or Path(paths.path("SO101_LEROBOT"))
    dst = args.dst or Path(paths.path("SO101_LEROBOT_V21"))
    if args.exclude_episodes == "none":
        exclude = set()
    elif args.exclude_episodes:
        exclude = {int(x) for x in args.exclude_episodes.split(",") if x.strip()}
    else:
        exclude = set(val_split(args.split_from or paths.path("SO101_HDF5_ABS")))
    convert(src, dst, size=args.image_size, limit=args.limit or None, exclude=exclude or None)
    if args.verify:
        verify(dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
