"""One episode and its record: the policy acts until the task is done or the step budget is spent, the goal
predicates' progress kept; one JSONL row per episode (a stopped run resumes) and the optional video."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from raag.envs.libero.client.base import ChunkExecutor
from raag.envs.libero.sim import LiberoSim


@dataclass
class EpisodeResult:
    success: bool
    steps: int
    policy_seconds: float
    wall_seconds: float
    progress: list   # [(t, [holds, ...]), ...]: the goal predicates at the start and after every step that changed them
    frames: list     # the front camera's picture before every step (keep_frames; "wrist": the wrist camera's beside it)


def run_episode(sim: LiberoSim, executor: ChunkExecutor, obs: dict, *, max_steps: int,
                keep_frames: bool | str = False) -> EpisodeResult:
    """Run from the current sim state until success or ``max_steps`` actions."""
    frames: list = []
    t0, policy_s, done = time.time(), 0.0, False
    progress: list = [(0, sim.goal_progress())]
    t = 0
    while t < max_steps:
        pobs = sim.policy_obs(obs)
        if keep_frames:
            frames.append(np.concatenate([pobs.image, pobs.wrist_image], axis=1) if keep_frames == "wrist"
                          else pobs.image)
        tq = time.time()
        action = executor.next_action(pobs)
        policy_s += time.time() - tq
        obs, _, done, _ = sim.step(action)
        prog = sim.goal_progress()
        if prog != progress[-1][1]:
            progress.append((t + 1, prog))
        t += 1
        if done:
            break
    return EpisodeResult(bool(done), t, policy_s, time.time() - t0, progress, frames)


def jsonable(x):
    """Plain JSON types (numpy scalars / arrays / sets / tuples inside a record)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def read_jsonl(path) -> list[dict]:
    """The records of a JSONL file; a line that does not parse (a write cut short, another shard's line being
    written) is skipped with a warning: its episode counts as not done."""
    out = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"[io] skipping unreadable line {n} of {path}", file=sys.stderr)
    return out


def append_jsonl(path, rec: dict) -> None:
    """Append one record; a partial last line left by a write cut short is dropped first."""
    with open(path, "ab+") as f:
        if f.tell():   # append mode starts at the end
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.seek(0)
                f.truncate(f.read().rfind(b"\n") + 1)
        f.write((json.dumps(rec) + "\n").encode("utf-8"))


def load_done(ep_file: Path) -> set[tuple[str, int]]:
    if not ep_file.exists():
        return set()
    return {(rec["scene"], int(rec["trial"])) for rec in read_jsonl(ep_file)}


def load_done_all(run_dir: Path) -> set[tuple[str, int]]:
    """Episodes recorded by any shard of a run, so a resumed run may use a different shard count."""
    done: set[tuple[str, int]] = set()
    for f in sorted(run_dir.glob("episodes.shard*.jsonl")):
        done |= load_done(f)
    return done


def record_episode(out: Path, ep_file: Path, rec: dict, res: EpisodeResult, *, save_video: bool) -> None:
    name = f"{rec['scene']}__t{rec['trial']}"
    if save_video and res.frames:
        import imageio

        (out / "videos").mkdir(exist_ok=True)
        imageio.mimwrite(out / "videos" / f"{name}__{'S' if res.success else 'F'}.mp4", res.frames, fps=20)
    append_jsonl(ep_file, rec)
