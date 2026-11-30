"""Thin wrapper that runs the official ``lerobot-record`` through a config's planned episodes."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import yaml

from ..calibration.profile import validate_profile
from .config import (
    DEFAULT_COLLECTION_CONFIG,
    REPO_ROOT,
    available_collection_configs,
    build_lerobot_config,
    expand_episode_metadata,
    load_collection_config,
    resolve_collection_config,
)
from .session import (
    CONTRACT_FILENAME,
    build_collection_contract,
    collection_contract_errors,
    episode_guidance,
)

DATASET_OUTPUT_ROOT = REPO_ROOT / "real_robot" / "outputs" / "datasets"
# A question answered sooner was not read: the key was pressed for something else.
SOONEST_ANSWER_S = 1.0

def _repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate.resolve() if candidate.is_absolute() else (REPO_ROOT / candidate).resolve()


def recorded_episode_count(dataset_root: str | Path) -> int:
    """Return LeRobot's committed episode count, rejecting partial roots."""
    root = _repo_path(dataset_root)
    if not root.exists():
        return 0

    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        if any(root.iterdir()):
            raise RuntimeError(
                f"Dataset directory exists but {info_path} is missing; it may be a partial dataset "
                "left by an interrupted run. Inspect it or move it into rejected; do not overwrite it."
            )
        return 0

    info = json.loads(info_path.read_text(encoding="utf-8"))
    count = int(info.get("total_episodes", -1))
    if count < 0:
        raise RuntimeError(f"{info_path} has no valid total_episodes")
    return count


def remove_empty_dataset_root(dataset_root: Path, allowed_root: Path | None = None) -> bool:
    """Delete a zero-episode shell so LeRobot can create the task root again."""
    if not dataset_root.exists() or recorded_episode_count(dataset_root) != 0:
        return False
    allowed = (allowed_root or DATASET_OUTPUT_ROOT).resolve()
    target = dataset_root.resolve()
    if target == allowed or not target.is_relative_to(allowed):
        raise RuntimeError(f"Refusing to remove dataset shell outside {allowed}: {target}")
    shutil.rmtree(target)
    return True


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Guide efficient LeRobot sessions with one connection per manifest batch."
        )
    )
    parser.add_argument(
        "--config",
        default=os.environ.get("RAAG_COLLECTION_CONFIG", DEFAULT_COLLECTION_CONFIG),
        help="Config short name or YAML path (default: put_on_plate_120).",
    )
    parser.add_argument(
        "--list-configs", action="store_true", help="List runnable task configs and exit."
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip the Enter confirmation for the first episode only.",
    )
    parser.add_argument("--once", action="store_true", help="Exit after one recording attempt.")
    parser.add_argument(
        "--session-size",
        type=int,
        default=0,
        help="Maximum episodes per hardware connection; 0 uses the whole remaining plan.",
    )
    preview = parser.add_mutually_exclusive_group()
    preview.add_argument(
        "--preview", dest="preview", action="store_true", help="Force-enable camera preview."
    )
    preview.add_argument(
        "--no-preview", dest="preview", action="store_false", help="Disable camera preview."
    )
    parser.set_defaults(preview=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print guidance and the command without starting hardware.",
    )
    return parser.parse_args()


def session_episode_count(
    metadata: dict[str, Any],
    episode_index: int,
    requested_size: int,
    once: bool,
    planned_last: int | None = None,
) -> int:
    """Choose a session length; zero keeps one process for the remaining plan."""
    last = int(metadata["episodes"][1]) if planned_last is None else int(planned_last)
    remaining = last - episode_index + 1
    if remaining <= 0:
        raise ValueError(f"Episode {episode_index} is outside its configured plan")
    if once:
        return 1
    return remaining if requested_size == 0 else min(remaining, requested_size)


def _forget_typed_keys() -> None:
    """Drop the keys typed so far: the session heard them itself, but the console still holds them for the next question."""
    try:
        import msvcrt
    except ImportError:   # not Windows
        import termios

        try:
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
        except (termios.error, ValueError, OSError):   # not a terminal
            pass
        return
    while msvcrt.kbhit():
        msvcrt.getwch()


def wait_to_reconnect() -> bool:
    """Let the operator put the leader into the follower's pose, which the follower moves to on connecting; False ends."""
    if not sys.stdin.isatty():
        print("\nThere is no keyboard to wait at: the recorder ends. The next run goes on from here.")
        return False
    print(
        "\nThe arms connect again now, and the follower then moves to the leader: first put the leader into the "
        "follower's pose.",
        flush=True,
    )
    while True:
        _forget_typed_keys()
        asked = time.monotonic()
        try:
            answer = input("Press ENTER to connect (q ends; the next run goes on from here): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        if answer in ("", "q") and time.monotonic() - asked >= SOONEST_ANSWER_S:
            return answer == ""


def _record_one(
    args: argparse.Namespace,
    config: dict[str, Any],
    dataset_root: Path,
    episodes: dict[int, dict[str, Any]],
    skip_confirmation: bool,
) -> tuple[str, int]:
    before_count = recorded_episode_count(dataset_root)
    print(f"Progress: {before_count}/{len(episodes)} episodes committed.")
    if before_count not in episodes:
        if before_count > max(episodes):
            print(f"All {len(episodes)} planned episodes are recorded.")
            return "complete", 0
        raise RuntimeError(f"The config does not define the next episode {before_count}")

    metadata = episodes[before_count]
    session_count = session_episode_count(
        metadata,
        before_count,
        requested_size=args.session_size,
        once=args.once,
        planned_last=max(episodes),
    )
    session_last = before_count + session_count - 1
    previous = episodes.get(before_count - 1)
    print(episode_guidance(metadata, dataset_root, previous=previous), flush=True)
    print(
        f"Persistent session: episodes {before_count}–{session_last} (up to {session_count}); "
        "the arms, cameras and preview stay connected."
    )
    lerobot_config = build_lerobot_config(config, str(metadata["instruction"]))
    lerobot_config["resume"] = before_count > 0
    lerobot_config["dataset"]["num_episodes"] = session_count
    if args.preview is not None:
        lerobot_config["display_data"] = bool(args.preview)
    preview_enabled = bool(lerobot_config.get("display_data", False))
    print(
        f"Camera preview: {'on (Rerun window, both cameras)' if preview_enabled else 'off'}",
        flush=True,
    )
    if args.dry_run:
        print("DRY RUN: the arms and cameras are not connected.")
    elif not skip_confirmation:
        print("Connecting the hardware and opening the preview; the session process then waits for Enter.")

    print("\nStart teleoperating once START Recording episode appears.", flush=True)
    print(
        "Right arrow: finish and save; Enter: reset done; left arrow: discard and re-record; q: end the session.\n",
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="raag_lerobot_record_") as temp_dir:
        effective_config = Path(temp_dir) / "effective_record.yaml"
        effective_config.write_text(
            yaml.safe_dump(lerobot_config, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        collection_contract = build_collection_contract(
            config, resolve_collection_config(args.config), episodes
        )
        if (dataset_root / CONTRACT_FILENAME).is_file():
            errors = collection_contract_errors(dataset_root, collection_contract)
            if errors:
                raise RuntimeError(
                    "; ".join(errors) + f". The first saved episode fixed the config (ports and camera indices too), "
                    f"the calibration and the URDF in {dataset_root / CONTRACT_FILENAME}: put them back, or record "
                    "into a dataset of its own."
                )
        session_payload = {
            "schema_version": 1,
            "dataset_root": str(dataset_root),
            "motor_models": config["lerobot"]["robot"].get("motor_models"),
            "collection_contract": collection_contract,
            "episodes": {
                str(index): episodes[index]
                for index in range(before_count, session_last + 1)
            },
            "skip_initial_confirmation": bool(skip_confirmation),
        }
        session_path = Path(temp_dir) / "session.json"
        session_path.write_text(
            json.dumps(session_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        command = [
            sys.executable,
            "-m",
            "real_robot.collection.debounced_lerobot_record",
            "--config_path",
            str(effective_config),
        ]
        if args.dry_run:
            print("The official config is the base config merged with the task config.")
            print("Command:", subprocess.list2cmdline(command))
            return "dry_run", 0

        if before_count == 0:
            if remove_empty_dataset_root(dataset_root):
                print(f"Removed the zero-episode dataset directory: {dataset_root}")

        environment = os.environ.copy()
        environment["PYTHONNOUSERSITE"] = "1"
        environment["RAAG_RECORD_SESSION"] = str(session_path)
        try:
            result = subprocess.run(command, cwd=REPO_ROOT, env=environment, check=False)
            return_code = int(result.returncode)
        except KeyboardInterrupt:
            return_code = 130

    after_count = recorded_episode_count(dataset_root)
    print("\n" + "=" * 72)
    if before_count < after_count <= before_count + session_count:
        saved_last = after_count - 1
        print(
            f"Saved episodes {before_count}–{saved_last} ({after_count - before_count} episodes); "
            f"the dataset now has {after_count}."
        )
        next_metadata = episodes.get(after_count)
        ended = after_count < before_count + session_count
        if next_metadata is None:
            print("The collection plan is complete; run the final dataset audit next.")
        elif ended:
            print(episode_guidance(next_metadata, dataset_root, previous=episodes[saved_last]))
        print("=" * 72)
        if next_metadata is None:
            return "complete", 0
        if ended:
            print("The operator ended the session; the next run resumes from the episode above.")
            return "quit", 0
        return "saved", 0

    if after_count == before_count:
        print(f"No new episode (still {before_count}).")
        if return_code:
            print(f"The recording subprocess failed (code={return_code}); not retrying.")
            status = "error"
        else:
            print("The operator ended the session; this episode was not saved.")
            status = "quit"
    else:
        print(f"WARNING: the episode count changed unexpectedly from {before_count} to {after_count}; stop collecting and inspect the dataset.")
        status = "error"
    print("=" * 72)
    return status, return_code


def main() -> int:
    args = _parse_args()
    if args.session_size < 0:
        raise ValueError("--session-size must be zero or positive")
    if args.list_configs:
        print("Available collection configs:")
        for name, path in available_collection_configs().items():
            config = load_collection_config(path)
            count = len(expand_episode_metadata(config))
            marker = " (default)" if name == DEFAULT_COLLECTION_CONFIG else ""
            print(f"  {name}{marker}: {count} episodes -> {config['dataset']['root']}")
        return 0

    config_path = resolve_collection_config(args.config)
    print(f"Collection config: {config_path.relative_to(REPO_ROOT)}")

    config = load_collection_config(config_path)
    dataset_root = _repo_path(config["dataset"]["root"])
    episodes = expand_episode_metadata(config)
    installed_lerobot = version("lerobot")
    expected_lerobot = str(config["recording"]["lerobot_version"])
    if installed_lerobot != expected_lerobot:
        raise RuntimeError(
            f"LeRobot version drift: installed={installed_lerobot}, "
            f"collection contract={expected_lerobot}"
        )
    profile_root = _repo_path(config["dataset"]["calibration_profile"])
    calibration_report = validate_profile(profile_root)
    print(
        "Geometric calibration: "
        f"{calibration_report['status']}"
        f" (failed checks: {calibration_report.get('failed_checks', [])})",
        flush=True,
    )
    if calibration_report["status"] != "accepted":
        print(
            "Note: demonstrations can still be recorded and trained on, but are not marked "
            "RAAG metric-geometry ready; finish the top-camera extrinsics before collecting policy memory.",
            flush=True,
        )
    if (
        not args.dry_run
        and importlib.util.find_spec("lerobot.scripts.lerobot_record") is None
    ):
        raise RuntimeError(
            "Cannot import lerobot.scripts.lerobot_record in this Python environment; "
            "use the lerobot environment with LeRobot installed."
        )

    first_attempt = True
    while True:
        if not first_attempt and not wait_to_reconnect():
            return 0
        status, return_code = _record_one(
            args,
            config,
            dataset_root,
            episodes,
            skip_confirmation=bool(args.yes and first_attempt),
        )
        first_attempt = False
        if status in {"quit", "complete", "dry_run"}:
            return return_code
        if status == "error":
            return return_code if return_code else 1
        if args.once:
            return return_code


if __name__ == "__main__":
    raise SystemExit(main())
