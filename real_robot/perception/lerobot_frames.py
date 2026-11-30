"""Read full-resolution camera frames out of a LeRobot v3 dataset, per episode.

Frames come at the resolution the camera was calibrated at (the HDF5 export is resized), are
located through each episode's frame range in `meta/episodes/`, and are decoded with PyAV, which
reads the AV1 videos common OpenCV builds cannot.
"""

from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass
class EpisodeVideo:
    """Where one episode's frames live inside a packed video file."""

    episode_index: int
    path: Path
    start: int      # first frame index within the file, inclusive
    length: int     # number of frames belonging to this episode


class LeRobotVideoIndex:
    """Maps ``(episode, camera)`` to a frame range inside a packed mp4."""

    def __init__(self, root: str | Path, camera: str = "observation.images.top"):
        self.root = Path(root)
        self.camera = camera
        info_path = self.root / "meta" / "info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"Not a LeRobot dataset root: {self.root}")
        self.info = json.loads(info_path.read_text(encoding="utf-8"))
        self._episodes = self._read_episode_meta()

    def _read_episode_meta(self) -> dict[int, EpisodeVideo]:
        import pandas as pd

        files = sorted(glob.glob(str(self.root / "meta" / "episodes" / "*" / "*.parquet")))
        if not files:
            raise FileNotFoundError(f"No episode metadata under {self.root}/meta/episodes")
        frame = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

        # v3 names these columns per video key; without from_timestamp the episode starts the file.
        chunk_col = f"videos/{self.camera}/chunk_index"
        file_col = f"videos/{self.camera}/file_index"
        from_col = f"videos/{self.camera}/from_timestamp"
        needed = {chunk_col, file_col}
        missing = needed - set(frame.columns)
        if missing:
            raise KeyError(
                f"Episode metadata has no {sorted(missing)}; columns are {list(frame.columns)}"
            )

        fps = float(self.info["fps"])
        template = str(self.info["video_path"])
        episodes: dict[int, EpisodeVideo] = {}
        # Rows via iloc: itertuples would rename these column names, which contain "/" and ".".
        for position in range(len(frame)):
            row = frame.iloc[position]
            index = int(row["episode_index"])
            relative = template.format(
                video_key=self.camera,
                chunk_index=int(row[chunk_col]),
                file_index=int(row[file_col]),
            )
            start_time = float(row[from_col]) if from_col in frame.columns else 0.0
            episodes[index] = EpisodeVideo(
                episode_index=index,
                path=self.root / relative,
                start=int(round(start_time * fps)),
                length=int(row["length"]),
            )
        return episodes

    @property
    def episode_indices(self) -> list[int]:
        return sorted(self._episodes)

    def episode(self, index: int) -> EpisodeVideo:
        if index not in self._episodes:
            raise KeyError(f"Episode {index} not in {self.root}")
        return self._episodes[index]

    def frames(self, index: int) -> Iterator[np.ndarray]:
        """Yield this episode's RGB frames, in order, as (H, W, 3) uint8."""
        import av

        entry = self.episode(index)
        with av.open(str(entry.path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            emitted = 0
            position = 0
            for frame in container.decode(stream):
                if position >= entry.start:
                    yield frame.to_ndarray(format="rgb24")
                    emitted += 1
                    if emitted >= entry.length:
                        return
                position += 1
        if emitted < entry.length:
            raise RuntimeError(
                f"Episode {index}: decoded {emitted} of {entry.length} frames from {entry.path}"
            )


class LeRobotFrameTable:
    """The per-frame non-video columns: joint state, action, and which task each episode is.

    Read from the same dataset as `LeRobotVideoIndex`, so joints and frames share one index.
    """

    def __init__(self, root: str | Path):
        import pandas as pd

        self.root = Path(root)
        files = sorted(glob.glob(str(self.root / "data" / "*" / "*.parquet")))
        if not files:
            raise FileNotFoundError(f"No frame data under {self.root}/data")
        self._frame = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

        tasks = self.root / "meta" / "tasks.parquet"
        self._tasks: dict[int, str] = {}
        if tasks.is_file():
            table = pd.read_parquet(tasks).reset_index()
            self._tasks = dict(zip(table["task_index"], table["task"]))

    @property
    def episode_indices(self) -> list[int]:
        return sorted(int(i) for i in self._frame["episode_index"].unique())

    def episode(self, index: int) -> dict:
        """``{state: (T,6), action: (T,6), task: str}`` for one episode, in frame order."""
        rows = self._frame[self._frame["episode_index"] == index]
        if rows.empty:
            raise KeyError(f"Episode {index} not in {self.root}")
        rows = rows.sort_values("frame_index")
        task_index = int(rows["task_index"].iloc[0])
        return {
            "state": np.stack(rows["observation.state"].to_numpy()).astype(np.float64),
            "action": np.stack(rows["action"].to_numpy()).astype(np.float32),
            "task": self._tasks.get(task_index, ""),
            "task_index": task_index,
        }
