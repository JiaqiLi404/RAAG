"""Interactive SO101 test sessions: the frozen OFT policy alone and with RAAG, labelled per trial.

A session runs on the robot computer; the inference computer answers with the actions of the policy, alone or with RAAG.
It runs one instruction on one served policy and compares one or more arms
(``--arms direct,sim,real``). For every object placement each arm runs once, in a fresh random
order (a randomized complete block); the operator restores the placement between arms and
labels every rollout, so the session log (``interactive_session_*.jsonl``) is the result table.
The arm and both cameras are connected once per session; torque is released between rollouts.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..remote_access import client_headers
from ..so101 import REPO_ROOT, append_jsonl, load_yaml
from .deploy.robot_io import WrongMotorCalibration
from .deploy.wire import calibration_identity
from .evaluate_so101 import (
    DEFAULT_CONFIG,
    connect_session_robot,
    run_hardware,
    run_mode,
    validate_config,
)

DEFAULT_HARDWARE_CONFIG = REPO_ROOT / (
    "real_robot/configs/collection/_base/so101_dual_camera_black_plate.yaml"
)


@dataclass(frozen=True)
class Choice:
    """One menu choice and the English phrase inserted into the instruction."""

    label: str
    phrase: str
    note: str = ""


OBJECTS = (
    Choice("carrot", "carrot"),
    Choice("banana", "banana"),
    Choice("orange (ball)", "orange"),
)
PLATE_COLOURS = (
    Choice("black plate", "black"),
    Choice("white plate", "white"),
)


def compose_instruction(object_phrase: str, plate_colour: str) -> str:
    """The policy instruction, in the form used for training."""
    object_phrase = object_phrase.strip()
    plate_colour = plate_colour.strip()
    if not object_phrase or not plate_colour:
        raise ValueError("object and plate colour must be non-empty")
    return f"Put the {object_phrase} on the {plate_colour} plate."


def _choose(
    title: str,
    choices: Sequence[Choice],
    custom_prompt: str,
    input_fn: Callable[[str], str] = input,
) -> Choice | None:
    """Read one numbered choice; ``q`` quits and ``c`` takes custom text."""
    while True:
        print(f"\n{title}")
        for index, choice in enumerate(choices, start=1):
            suffix = f" ({choice.note})" if choice.note else ""
            print(f"  {index}. {choice.label} -> {choice.phrase}{suffix}")
        print("  c. custom")
        print("  q. quit")
        answer = input_fn("Choose: ").strip().lower()
        if answer == "q":
            return None
        if answer == "c":
            phrase = input_fn(custom_prompt).strip()
            if phrase:
                return Choice(phrase, phrase, "custom")
            print("Input must not be empty.")
            continue
        try:
            index = int(answer) - 1
        except ValueError:
            index = -1
        if 0 <= index < len(choices):
            return choices[index]
        print("Invalid choice; try again.")


def choose_instruction(
    input_fn: Callable[[str], str] = input,
) -> tuple[Choice, Choice, str] | None:
    """Ask for the object and the plate colour; None if the operator quits."""
    object_choice = _choose("Which object?", OBJECTS, "Object name (English): ", input_fn)
    if object_choice is None:
        return None
    plate_choice = _choose(
        "Which plate colour?", PLATE_COLOURS, "Plate colour (English): ", input_fn
    )
    if plate_choice is None:
        return None
    instruction = compose_instruction(object_choice.phrase, plate_choice.phrase)
    return object_choice, plate_choice, instruction


# ---- arms, outcomes, provenance ------------------------------------------------------------ #

DEFAULT_SIM_MEMORY_TAG = "sim_ms25_v2"
DEFAULT_REAL_MEMORY_TAG = "carrot30_v1"


@dataclass(frozen=True)
class Arm:
    """One condition of a session: the policy alone, or with RAAG on one memory bank."""

    key: str
    label: str
    raag: bool
    memory_tag: str | None = None
    allow_cross_domain_bank: bool = False


def build_arms(spec: str, sim_memory_tag: str, real_memory_tag: str) -> list[Arm]:
    """``"direct,sim,real"`` -> those arms in that order; only the sim bank crosses domains."""
    known = {
        "direct": Arm("direct", "VLA alone", raag=False),
        "sim": Arm(
            "sim",
            "VLA + sim memory",
            raag=True,
            memory_tag=sim_memory_tag,
            allow_cross_domain_bank=True,
        ),
        "real": Arm("real", "VLA + real memory", raag=True, memory_tag=real_memory_tag),
    }
    keys = [key.strip().lower() for key in str(spec).split(",") if key.strip()]
    if not keys:
        raise ValueError("--arms names no arm")
    unknown = sorted(set(keys) - set(known))
    if unknown:
        raise ValueError(f"unknown arm(s) {unknown}; choose from {sorted(known)}")
    if len(set(keys)) != len(keys):
        raise ValueError(f"an arm is listed twice: {keys}")
    return [known[key] for key in keys]


def arm_config(config: dict[str, Any], arm: Arm) -> dict[str, Any]:
    """The evaluation config one arm runs with: its own bank and cross-domain admission."""
    result = copy.deepcopy(config)
    if arm.raag:
        raag = result.setdefault("raag", {})
        raag["memory_tag"] = arm.memory_tag
        raag["allow_cross_domain_bank"] = arm.allow_cross_domain_bank
    validate_config(result)
    return result


def block_order(arms: Sequence[Arm], rng: random.Random) -> list[Arm]:
    """Every arm once, in a fresh random order: one block of a randomized complete design."""
    order = list(arms)
    rng.shuffle(order)
    return order


def next_position_label(previous: str | None, typed: str) -> str:
    """What the operator typed, else the label after ``previous`` (P1, P2, ...; L3 -> L4)."""
    typed = typed.strip()
    if typed:
        return typed
    if previous is None:
        return "P1"
    match = re.fullmatch(r"(.*?)(\d+)", previous)
    if match:
        return f"{match.group(1)}{int(match.group(2)) + 1}"
    return f"{previous}2"


# key -> (recorded outcome, menu text). void does not count and is rerun at the same placement;
# error is recorded when the rollout itself raised.
OUTCOMES = {
    "s": ("success", "success: placed on the plate"),
    "g": ("grasp_only", "grasped, not placed"),
    "f": ("fail", "fail: not grasped"),
    "x": ("void", "void: does not count, rerun this placement"),
}
SCORED_OUTCOMES = ("success", "grasp_only", "fail")


def ask_outcome(input_fn: Callable[[str], str] = input) -> str:
    """The operator's label for the rollout just run."""
    prompt = (
        "Outcome: "
        + "  ".join(f"[{key}] {label}" for key, (_, label) in OUTCOMES.items())
        + "\nChoose: "
    )
    while True:
        answer = input_fn(prompt).strip().lower()
        if answer in OUTCOMES:
            return OUTCOMES[answer][0]
        print("Type " + " / ".join(OUTCOMES) + ".")


def fetch_policy_info(server_url: str, timeout_s: float = 30.0) -> tuple[dict[str, Any] | None, str]:
    """What the inference computer has (``GET /info``): its checkpoint, memories and calibration; or None, and why."""
    try:
        request = urllib.request.Request(f"{server_url.rstrip('/')}/info", headers=client_headers())
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            value = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code == 401:
            return None, "it refuses this computer's token: copy its token file to ~/.raag/gpu_token"
        return None, f"it answers with an error ({error.code}): its terminal says why"
    except (OSError, ValueError) as error:
        return None, f"it does not answer: is serve.sh running, and the tunnel open? ({error})"
    return (value, "") if isinstance(value, dict) else (None, "it answers with something else")


def raag_problems(
    info: dict[str, Any] | None, arms: Sequence[Arm], object_name: str | None = None, reason: str = ""
) -> list[str]:
    """What the inference computer lacks for the arms with RAAG, in a session on ``object_name`` (None: on any)."""
    tags = sorted({str(arm.memory_tag) for arm in arms if arm.raag})
    if not tags:
        return []
    if info is None:
        return [reason or "it does not answer"]
    if "memories" not in info:
        return ["it is of an older version, without RAAG: update the repository there, then start serve.sh again"]
    problems = []
    for tag in tags:
        objects = info["memories"].get(tag)
        if objects is None:
            problems.append(f"it has no memory {tag} (it has {', '.join(sorted(info['memories'])) or 'none'})")
        elif object_name is not None and object_name not in objects:
            problems.append(f"its memory {tag} has no {object_name} (it has {', '.join(sorted(objects))})")
    here, there = calibration_identity(), info.get("calibration")
    if there is None:
        problems.append("it has no calibration: copy real_robot/outputs/calibration_data to it")
    elif there != here:
        problems.append(
            f"its calibration ({there['profile']}) is not this computer's ({(here or {}).get('profile')}): replace its "
            "real_robot/outputs/calibration_data by this computer's"
        )
    return problems


def _session_record(
    *,
    attempt: int,
    started: datetime,
    instruction: str,
    object_choice: Choice,
    plate_choice: Choice,
    arm: Arm,
    config: dict[str, Any],
    status: str,
    rollout_log: Path | None,
    error: str | None,
    outcome: str | None,
    policy: dict[str, Any] | None,
    position: str,
    block: int,
    order: Sequence[str],
    seed: int,
) -> dict[str, Any]:
    raag = config.get("raag") or {}
    return {
        "attempt": attempt,
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "instruction": instruction,
        "object": object_choice.phrase,
        "plate_colour": plate_choice.phrase,
        "mode": run_mode(_localization(config) if arm.raag else None),
        "memory_tag": str(raag.get("memory_tag", "v1")) if arm.raag else None,
        "allow_cross_domain_bank": bool(
            arm.raag and raag.get("allow_cross_domain_bank", False)
        ),
        "arm": arm.key,
        "position": position,
        "block": block,
        "block_order": list(order),
        "seed": seed,
        "outcome": outcome,
        "policy": policy,
        "status": status,
        "rollout_log": str(rollout_log) if rollout_log else None,
        "error": error,
    }


# ---- command line and config --------------------------------------------------------------- #


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--hardware-config", type=Path, default=DEFAULT_HARDWARE_CONFIG)
    parser.add_argument("--server-url", default="http://127.0.0.1:8777", help="the inference computer's port")
    parser.add_argument(
        "--arms",
        default="direct",
        help="arms to compare, from direct, sim and real (default: direct)",
    )
    parser.add_argument(
        "--raag-localization",
        choices=("guidance", "blend"),
        help="localization operator of the RAAG arms (default: the config's raag.localization)",
    )
    parser.add_argument(
        "--sim-memory-tag",
        default=DEFAULT_SIM_MEMORY_TAG,
        help="memory of the sim arm, on the inference computer (converted from simulation)",
    )
    parser.add_argument(
        "--real-memory-tag",
        default=DEFAULT_REAL_MEMORY_TAG,
        help="memory of the real arm, on the inference computer (built from demonstrations)",
    )
    parser.add_argument(
        "--seed", type=int, help="seed of the per-placement arm order (default: drawn and logged)"
    )
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--open-loop-steps", type=int, default=10)
    parser.add_argument(
        "--action-interpolation-steps",
        type=int,
        help="10 Hz hardware substeps per policy target (default: the config's)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="exercise the menus and the session log without hardware",
    )
    parser.add_argument(
        "--no-camera-preview",
        action="store_true",
        help="do not open the window with both live camera views",
    )
    return parser.parse_args(argv)


def _evaluation_config(args: argparse.Namespace) -> dict[str, Any]:
    """The evaluation config with this session's command-line overrides, validated."""
    config = load_yaml(args.config.resolve())
    config["robot"]["hardware_config"] = str(args.hardware_config.resolve())
    config["evaluation"]["max_steps"] = args.max_steps
    config["evaluation"]["open_loop_steps"] = args.open_loop_steps
    if args.action_interpolation_steps is not None:
        config["evaluation"]["action_interpolation_steps"] = (
            args.action_interpolation_steps
        )
    if args.raag_localization:
        config.setdefault("raag", {})["localization"] = args.raag_localization
    validate_config(config)
    return config


def _localization(config: dict[str, Any]) -> str:
    return str((config.get("raag") or {}).get("localization", "guidance"))


# ---- one hardware connection per session ---------------------------------------------------- #


def compose_preview(frames: Sequence[Any], height: int = 360) -> Any:
    """RGB frames side by side at one height, as a single BGR image for ``cv2.imshow``."""
    import cv2
    import numpy as np

    tiles = []
    for frame in frames:
        image = np.asarray(frame, dtype=np.uint8)
        width = max(1, round(image.shape[1] * height / float(image.shape[0])))
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        tiles.append(cv2.cvtColor(resized, cv2.COLOR_RGB2BGR))
    return np.concatenate(tiles, axis=1)


class CameraPreview:
    """Both live camera views in one window, read from each camera's latest frame (nothing consumed)."""

    WINDOW = "SO101 cameras: top | wrist"

    def __init__(
        self, robot: Any, names: Sequence[str] = ("top", "wrist"), period_s: float = 0.2
    ):
        self.robot = robot
        self.names = tuple(names)
        self.period_s = float(period_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="camera-preview", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def latest_frames(self) -> list[Any] | None:
        frames = []
        for name in self.names:
            camera = self.robot.cameras[name]
            with camera.frame_lock:
                frame = camera.latest_frame
            if frame is None:
                return None
            frames.append(frame)
        return frames

    def _run(self) -> None:
        import cv2

        shown = False
        try:
            cv2.namedWindow(self.WINDOW, cv2.WINDOW_NORMAL)
            while not self._stop.is_set():
                frames = self.latest_frames()
                if frames is not None:
                    cv2.imshow(self.WINDOW, compose_preview(frames))
                    shown = True
                cv2.waitKey(1)
                if shown and cv2.getWindowProperty(self.WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return  # the operator closed the window
                self._stop.wait(self.period_s)
        except Exception as exc:  # noqa: BLE001 - a preview must never end the session
            print(f"\nCamera preview failed ({type(exc).__name__}: {exc}); the test goes on.", flush=True)
        finally:
            try:
                cv2.destroyWindow(self.WINDOW)
            except Exception:  # noqa: BLE001
                pass


class HardwareSession:
    """The arm and both cameras, connected once and reused by every rollout of a session."""

    def __init__(
        self,
        config: dict[str, Any],
        preview: bool = True,
        connect: Callable[[dict[str, Any]], Any] = connect_session_robot,
        input_fn: Callable[[str], str] = input,
    ):
        self.config = config
        self.preview_enabled = preview
        self._connect = connect
        self._input = input_fn
        self.robot: Any = None
        self.preview: CameraPreview | None = None

    def _open(self) -> None:
        started = time.perf_counter()
        self.robot = self._connect(self.config)
        print(
            f"Connected in {time.perf_counter() - started:.0f} s; the follower is limp and can "
            "be posed by hand.",
            flush=True,
        )
        if self.preview_enabled:
            self.preview = CameraPreview(self.robot)
            self.preview.start()
            print(f"Camera preview: window '{CameraPreview.WINDOW}'.", flush=True)

    def connect(self) -> bool:
        """Connect before the first rollout, retrying at the operator's word; False if they quit."""
        while True:
            print("\nConnecting the arm and both cameras (once per session) ...", flush=True)
            try:
                self._open()
                return True
            except Exception as exc:  # noqa: BLE001 - shown to the operator, who decides
                print(f"Connection failed: {type(exc).__name__}: {exc}")
                answer = self._input(
                    "Put it right, then: [Enter] retry  [q] quit: "
                    if isinstance(exc, WrongMotorCalibration)
                    else "Check the arm's power, USB and cameras: [Enter] retry  [q] quit: "
                )
                if answer.strip().lower() == "q":
                    return False

    def robot_for_rollout(self) -> Any:
        """The connected robot; reconnects first if a failed rollout left it disconnected."""
        if self.robot is None or not self.robot.is_connected:
            self._drop()
            print("\nThe arm or a camera disconnected; reconnecting ...", flush=True)
            self._open()
        return self.robot

    def _drop(self) -> None:
        if self.preview is not None:
            self.preview.stop()
            self.preview = None
        robot, self.robot = self.robot, None
        if robot is not None:
            try:
                if robot.is_connected:
                    robot.disconnect()
            except Exception:  # noqa: BLE001 - nothing left to do with a failing connection
                pass

    def close(self) -> None:
        """Release torque, close the bus and the cameras, and the preview window."""
        self._drop()


# ---- the operator's early stop ---------------------------------------------------------------- #


def _pending_console_keys() -> str:
    """Every key typed in this console since the last call, without waiting for one."""
    try:
        import msvcrt
    except ImportError:  # not Windows: a line typed into a terminal, Enter included
        import select
        import sys

        if not sys.stdin.isatty():
            return ""
        lines = []
        while select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline()
            if not line:
                break
            lines.append(line)
        return "".join(lines)
    keys = []
    while msvcrt.kbhit():
        keys.append(msvcrt.getwch())
    return "".join(keys)


class OperatorStop:
    """Enter or Space during a rollout ends it early; keys typed before its first poll do not."""

    KEYS = ("\r", "\n", " ")

    def __init__(self, read_keys: Callable[[], str] | None = None):
        self._read_keys = read_keys or _pending_console_keys
        self._armed = False
        self.fired = False

    def __call__(self) -> bool:
        keys = self._read_keys()
        if not self._armed:
            self._armed = True
            return False
        if any(key in self.KEYS for key in keys):
            self.fired = True
        return self.fired


# ---- one rollout ---------------------------------------------------------------------------- #


def _run_rollout(
    args: argparse.Namespace,
    config: dict[str, Any],
    object_phrase: str,
    instruction: str,
    raag_enabled: bool,
    session: HardwareSession,
) -> tuple[str, Path | None, str | None]:
    """Run one rollout on the session's arm; ``(status, rollout_log, error)``.

    Ctrl+C propagates to the caller. ``status`` is "stopped" when the operator ended the
    rollout early (Enter or Space, see ``OperatorStop``).
    """
    stop = OperatorStop()
    try:
        robot = session.robot_for_rollout()
        print(
            "Running: press Enter or Space to end this rollout early (torque is released); "
            "use the emergency stop in an emergency.",
            flush=True,
        )
        rollout_log = run_hardware(
            config,
            args.server_url,
            instruction,
            robot,
            object_name=object_phrase if raag_enabled else None,
            stop_requested=stop,
        )
        return ("stopped" if stop.fired else "complete"), rollout_log, None
    except KeyboardInterrupt:
        raise
    except Exception as exc:  # noqa: BLE001 - keep the interactive session alive
        return "error", None, f"{type(exc).__name__}: {exc}"
    finally:
        _pending_console_keys()  # keys typed during the rollout must not answer the next prompt


def _report_rollout(attempt: int, status: str, rollout_log: Path | None, error: str | None):
    if status == "dry_run":
        print("DRY RUN: no arm, camera or policy server was used.")
    elif status == "error":
        print(f"Rollout {attempt} failed: {error}")
        print("Torque released; check the scene before retrying.")
    elif status == "stopped":
        print(f"Rollout {attempt} ended early; torque released. Log: {rollout_log}")
    else:
        print(f"Rollout {attempt} ran to its step limit; torque released. Log: {rollout_log}")


# ---- the arm comparison --------------------------------------------------------------------- #


Executor = Callable[[dict[str, Any], bool], tuple[str, "Path | None", "str | None"]]


def run_arm_blocks(
    args: argparse.Namespace,
    config: dict[str, Any],
    arms: Sequence[Arm],
    selected: tuple[Choice, Choice, str],
    session_log: Path,
    policy: dict[str, Any] | None,
    seed: int,
    input_fn: Callable[[str], str] = input,
    execute: Executor | None = None,
    session: HardwareSession | None = None,
) -> int:
    """Randomized complete blocks: every arm once per placement, in a fresh random order.

    A void or failed rollout is rerun at the same placement before the block moves on.
    """
    object_choice, plate_choice, instruction = selected
    rng = random.Random(seed)
    configs = {arm.key: arm_config(config, arm) for arm in arms}
    if execute is None:

        def execute(arm_cfg: dict[str, Any], raag_enabled: bool):
            return _run_rollout(
                args, arm_cfg, object_choice.phrase, instruction, raag_enabled, session
            )

    attempt, block, position = 0, 0, None
    while True:
        default = next_position_label(position, "")
        typed = input_fn(f"\nNew placement label (Enter = {default}; q quits): ").strip()
        if typed.lower() == "q":
            return 0
        position = next_position_label(position, typed)
        block += 1
        queue = block_order(arms, rng)
        order = [arm.key for arm in queue]
        print(f"Placement {position} (block {block}): " + " -> ".join(a.label for a in queue))
        while queue:
            arm = queue[0]
            command = (
                input_fn(
                    f"\n[{position}] Set the placement, then [Enter] runs: {arm.label}"
                    "    [s] skip this arm  [q] quit: "
                )
                .strip()
                .lower()
            )
            if command == "q":
                return 0
            if command == "s":
                print(f"Skipped: {arm.label}")
                queue.pop(0)
                continue
            if command:
                print("Invalid key; nothing was run.")
                continue
            attempt += 1
            started = datetime.now(timezone.utc)
            print(f"\nRollout {attempt} | placement {position} | {arm.label}: {instruction}")
            if args.dry_run:
                status, rollout_log, error = "dry_run", None, None
            else:
                status, rollout_log, error = execute(configs[arm.key], arm.raag)
            _report_rollout(attempt, status, rollout_log, error)
            outcome = "error" if status == "error" else ask_outcome(input_fn)
            append_jsonl(
                session_log,
                _session_record(
                    attempt=attempt,
                    started=started,
                    instruction=instruction,
                    object_choice=object_choice,
                    plate_choice=plate_choice,
                    arm=arm,
                    config=configs[arm.key],
                    status=status,
                    rollout_log=rollout_log,
                    error=error,
                    outcome=outcome,
                    policy=policy,
                    position=position,
                    block=block,
                    order=order,
                    seed=seed,
                ),
            )
            print(f"Session log: {session_log}")
            if outcome in ("void", "error"):
                print(f"Does not count; rerun at the same placement: {arm.label}")
                continue
            queue.pop(0)
        print(f"\nPlacement {position}: all {len(order)} arms done.")


# ---- main ----------------------------------------------------------------------------------- #


def _print_header(
    args: argparse.Namespace,
    config: dict[str, Any],
    arms: Sequence[Arm],
    policy: dict[str, Any] | None,
) -> None:
    print("\nSO101 OFT interactive test")
    print(f"Inference computer: {args.server_url}")
    if policy:
        print(f"Checkpoint: {policy.get('checkpoint')} ({policy.get('server')})")
    elif not args.dry_run:
        print("Checkpoint: the server did not report one; the session log will not name it.")
    print("Arms: " + " / ".join(arm.label for arm in arms) + " (each once per placement)")
    if any(arm.raag for arm in arms):
        operator = (
            "linear blend of the policy step and a servo step toward the recalled endpoint"
            if _localization(config) == "blend"
            else "token-probability guidance"
        )
        print(f"RAAG localization, on the inference computer: {operator}")
        split = str((config.get("raag") or {}).get("memory_split", "train"))
        for arm in arms:
            if arm.raag:
                print(
                    f"  {arm.label}: bank {arm.memory_tag}/{split}"
                    + (" (converted from simulation)" if arm.allow_cross_domain_bank else "")
                )
    print(
        f"Per rollout: {args.max_steps} policy steps, {args.open_loop_steps}/10 steps of "
        "each chunk executed, actions checked against the envelope."
    )
    interpolation_steps = int(config["evaluation"].get("action_interpolation_steps", 1))
    if interpolation_steps > 1:
        print(
            f"Pacing: each policy target in {interpolation_steps} 10 Hz substeps; a full "
            f"chunk takes about {args.open_loop_steps * interpolation_steps / 10:.1f} s."
        )
    close_sync = config["evaluation"].get("gripper_close_sync") or {}
    if close_sync.get("enabled", False):
        print(
            "Gripper close sync: once the encoders show the close or stable contact, hold "
            f"{float(close_sync['settle_s']):.1f} s before lifting."
        )
    print("Torque is released after every rollout; reset the scene by hand.")
    print("Enter or Space during a rollout ends it early; then label the outcome.")
    print("Objects, plate and placements must match the policy's training data.")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.max_steps < 1:
        raise ValueError("--max-steps must be positive")
    arms = build_arms(args.arms, args.sim_memory_tag, args.real_memory_tag)
    config = _evaluation_config(args)
    if any(arm.raag for arm in arms):
        # Start the dashboard before the menus so it is up before the arm first moves.
        from .raag_debug_view import debug_view_from_config

        debug_view_from_config((config.get("raag") or {}).get("visualization"))
    session_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_log = (
        REPO_ROOT
        / config["evaluation"]["log_root"]
        / f"interactive_session_{session_stamp}.jsonl"
    )
    policy, reason = (None, "") if args.dry_run else fetch_policy_info(args.server_url)
    _print_header(args, config, arms, policy)
    problems = [] if args.dry_run else raag_problems(policy, arms, reason=reason)
    if problems:
        print("The inference computer is not ready for RAAG:\n- " + "\n- ".join(problems))
        return 1

    session = None
    if not args.dry_run:
        session = HardwareSession(config, preview=not args.no_camera_preview)
        try:
            connected = session.connect()
        except KeyboardInterrupt:
            session.close()
            print("\nInterrupted by the operator.")
            return 130
        if not connected:
            session.close()
            print("Quit before any rollout.")
            return 0
    try:
        return _session_loop(args, config, arms, session_log, policy, session)
    finally:
        if session is not None:
            session.close()


def _session_loop(
    args: argparse.Namespace,
    config: dict[str, Any],
    arms: Sequence[Arm],
    session_log: Path,
    policy: dict[str, Any] | None,
    session: HardwareSession | None,
) -> int:
    """Ask for the instruction, then run blocks of the arms until the operator quits."""
    selected = choose_instruction()
    if selected is None:
        print("Quit before any rollout.")
        return 0
    problems = [] if args.dry_run else raag_problems(policy, arms, selected[0].phrase)
    if problems:
        print("The inference computer is not ready for RAAG:\n- " + "\n- ".join(problems))
        return 1
    print(f"\nInstruction: {selected[2]} (fixed for this session)")
    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2**31)
    print(f"Arm-order seed: {seed} (logged with every trial)")
    try:
        return run_arm_blocks(
            args, config, arms, selected, session_log, policy, seed, session=session
        )
    except KeyboardInterrupt:
        print("\nInterrupted by the operator.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
