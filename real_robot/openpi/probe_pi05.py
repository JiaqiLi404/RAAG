"""Check a trained pi0.5 checkpoint against recorded SO101 episodes (the HDF5 export).

    python -m real_robot.openpi.probe_pi05 --step 10000        (or --checkpoint <dir>)

  replay      L1 in degrees of the predicted chunk against the recorded one, beside a hold-still
              baseline that repeats the current pose.
  vision      how far the predicted chunk moves when the images come from other episodes while
              the state stays fixed, beside a state swap as the control.

Prints the report as JSON (also written to --output) and exits 1 if the policy does not beat
the hold-still baseline.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from raag import paths
from real_robot.openpi import val_split
from real_robot.so101 import JOINT_NAMES

CONFIG = "pi05_so101"   # the openpi training config the checkpoints come from


def _load_episode(hdf5_root: Path, episode: int):
    import h5py

    matches = glob.glob(str(hdf5_root / f"*/episode_{episode:06d}.hdf5"))
    if not matches:
        raise FileNotFoundError(f"episode {episode} not under {hdf5_root}")
    with h5py.File(matches[0], "r") as handle:
        return {
            "top": np.asarray(handle["observations/images/top"], np.uint8),
            "wrist": np.asarray(handle["observations/images/wrist"], np.uint8),
            "qpos": np.asarray(handle["observations/qpos"], np.float32),
            "action": np.asarray(handle["action"], np.float32),
            "prompt": str(handle.attrs["language_instruction"]),
        }


def _observation(data, frame):
    """The keys `SO101Inputs` reads, in the shape the policy server would deliver them."""
    return {
        "observation/image": data["top"][frame],
        "observation/wrist_image": data["wrist"][frame],
        "observation/state": data["qpos"][frame],
        "prompt": data["prompt"],
    }


def replay(policy, hdf5_root: Path, episodes, frames_per_episode: int, chunk: int, seed: int):
    """Predicted chunk vs recorded, against the hold-still baseline."""
    import random

    rng = random.Random(seed)
    policy_error, hold_error, sampled = [], [], 0
    for episode in episodes:
        data = _load_episode(hdf5_root, episode)
        last = len(data["action"]) - chunk
        if last < 0:
            continue
        starts = sorted(rng.sample(range(last + 1), min(frames_per_episode, last + 1)))
        for start in starts:
            target = data["action"][start:start + chunk]
            predicted = np.asarray(policy.infer(_observation(data, start))["actions"])[:chunk]
            policy_error.append(np.abs(predicted - target).mean(axis=0))
            hold = np.repeat(data["qpos"][start][None, :], chunk, axis=0)
            hold_error.append(np.abs(hold - target).mean(axis=0))
            sampled += 1
    per_joint = np.mean(policy_error, axis=0)
    hold_per_joint = np.mean(hold_error, axis=0)
    return {
        "sampled_frames": sampled,
        "policy_l1_deg": float(per_joint.mean()),
        "hold_still_l1_deg": float(hold_per_joint.mean()),
        "improvement_ratio": float(hold_per_joint.mean() / max(per_joint.mean(), 1e-9)),
        "policy_l1_deg_per_joint": [round(float(v), 4) for v in per_joint],
        "hold_still_l1_deg_per_joint": [round(float(v), 4) for v in hold_per_joint],
        "beats_hold_still": bool(per_joint.mean() < hold_per_joint.mean()),
    }


def vision(policy, hdf5_root: Path, anchor: int, others, frame_ratio: float = 0.5):
    """How far the predicted chunk moves, in degrees, when the input changes.

    Compares the same input twice (determinism), the images swapped for other episodes'
    (scene_swaps), and the state swapped for one 20 or 40 frames later (proprio_control).
    """
    data = _load_episode(hdf5_root, anchor)
    frame = int(len(data["qpos"]) * frame_ratio)
    base = np.asarray(policy.infer(_observation(data, frame))["actions"])
    again = np.asarray(policy.infer(_observation(data, frame))["actions"])

    report = {"determinism_max_deg": float(np.abs(base - again).max()), "scene_swaps": {}}

    for other_index in others:
        other = _load_episode(hdf5_root, other_index)
        step = min(frame, len(other["qpos"]) - 1)
        swapped = dict(_observation(data, frame))
        swapped["observation/image"] = other["top"][step]
        swapped["observation/wrist_image"] = other["wrist"][step]
        delta = np.abs(np.asarray(policy.infer(swapped)["actions"]) - base).mean(axis=0)
        report["scene_swaps"][f"ep{other_index}"] = {
            "mean_deg": round(float(delta.mean()), 4),
            "per_joint": {n: round(float(v), 4) for n, v in zip(JOINT_NAMES, delta)},
        }

    controls = {}
    for offset in (20, 40):
        step = frame + offset
        if step >= len(data["qpos"]):
            continue
        swapped = dict(_observation(data, frame))
        swapped["observation/state"] = data["qpos"][step]
        delta = np.abs(np.asarray(policy.infer(swapped)["actions"]) - base).mean(axis=0)
        controls[f"proprio+{offset}"] = round(float(delta.mean()), 4)
    report["proprio_control"] = controls
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--checkpoint", type=Path)
    which.add_argument("--step", type=int, help="the checkpoint of this training step in PI05_SO101_RUN")
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--hdf5-root", type=Path, help="the absolute-target export (default: SO101_HDF5_ABS)")
    parser.add_argument("--episodes", default="", help="episodes to replay (default: the export's val split)")
    parser.add_argument("--frames-per-episode", type=int, default=20)
    parser.add_argument("--chunk", type=int, default=10)
    parser.add_argument("--seed", type=int, default=404)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.checkpoint is None:
        args.checkpoint = Path(paths.path("PI05_SO101_RUN")) / str(args.step)
    args.hdf5_root = args.hdf5_root or Path(paths.path("SO101_HDF5_ABS"))
    episodes = ([int(x) for x in args.episodes.split(",") if x.strip()] if args.episodes
                else val_split(args.hdf5_root))
    if not args.checkpoint.is_dir():
        raise SystemExit(f"no checkpoint at {args.checkpoint}")

    from openpi.policies import policy_config
    from openpi.training import config as _config

    train_config = _config.get_config(args.config)
    policy = policy_config.create_trained_policy(train_config, args.checkpoint)
    report = {
        "checkpoint": str(args.checkpoint),
        "config": args.config,
        "replay": replay(policy, args.hdf5_root, episodes, args.frames_per_episode,
                         args.chunk, args.seed),
        "vision": vision(policy, args.hdf5_root, episodes[0], episodes[1:3]),
    }
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    r = report["replay"]
    print(f"\nbeats_hold_still = {r['beats_hold_still']}  "
          f"({r['policy_l1_deg']:.2f} deg vs {r['hold_still_l1_deg']:.2f})")
    swaps = [v["mean_deg"] for v in report["vision"]["scene_swaps"].values()]
    print(f"scene swap moves the action by {np.mean(swaps):.4f} deg; "
          f"proprio swap by {max(report['vision']['proprio_control'].values(), default=0):.4f}")
    return 0 if r["beats_hold_still"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
