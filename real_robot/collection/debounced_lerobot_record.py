"""Run the official ``lerobot-record`` with release-debounced keys and operator-confirmed phases."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lerobot.utils.keyboard_input import (
    apply_recording_control,
    keyboard,
    pynput_can_capture,
)
from lerobot.utils.keyboard_input import (
    init_keyboard_listener as init_standard_keyboard_listener,
)

from ..openvla_oft.deploy.robot_io import WrongMotorCalibration, goals_at_the_present_pose, require_profile_in_motors
from .session import EpisodeSessionGuide


class KeyEdgeFilter:
    """Accept the first press for a key and reject repeats until release."""

    def __init__(self) -> None:
        self._pressed: set[str] = set()
        self._lock = threading.Lock()

    def press(self, name: str) -> bool:
        with self._lock:
            if name in self._pressed:
                return False
            self._pressed.add(name)
            return True

    def release(self, name: str) -> None:
        with self._lock:
            self._pressed.discard(name)


class ImmediateEpisodeCommit:
    """Save an episode as soon as recording ends, then skip LeRobot's own save after reset."""

    def __init__(
        self,
        official_save_episode: Callable[..., Any],
        on_committed: Callable[[int, object], None] | None = None,
        is_last: Callable[[int], bool] | None = None,
    ) -> None:
        self._official_save_episode = official_save_episode
        self._on_committed = on_committed
        self._is_last = is_last
        self._skip_for: object | None = None
        self._current_dataset: object | None = None

    @property
    def current_dataset(self) -> object | None:
        return self._current_dataset

    def commit_after_recording(self, dataset: object, events: dict) -> bool:
        """Save a valid episode immediately; return whether it was saved."""
        self._current_dataset = dataset
        if events.get("rerecord_episode") or events.get("stop_recording"):
            return False
        episode_index = int(getattr(dataset, "num_episodes"))
        self._official_save_episode(dataset)
        self._skip_for = dataset
        if self._on_committed is not None:
            self._on_committed(episode_index, dataset)
        last = self._is_last is not None and self._is_last(episode_index)
        print(f"SAVED episode {episode_index}" + (", the last of this session." if last
                                                  else ". Reset the scene, then press Enter."))
        return True

    def intercept_official_save(self, dataset: object, *args, **kwargs):
        """Consume LeRobot's delayed duplicate save after reset."""
        if self._skip_for is dataset:
            self._skip_for = None
            return None
        return self._official_save_episode(dataset, *args, **kwargs)


def _key_name(key: object) -> str | None:
    if keyboard is None:
        return None
    special = {
        keyboard.Key.right: "right",
        keyboard.Key.left: "left",
        keyboard.Key.esc: "esc",
        keyboard.Key.enter: "enter",
    }
    return special.get(key) or getattr(key, "char", None)


def _safe_stop(events: dict) -> None:
    """Stop without saving an incomplete recording buffer."""
    events["stop_recording"] = True
    events["exit_early"] = True
    if events.get("_phase") != "reset":
        # The official loop clears the current buffer when rerecord is set.
        events["rerecord_episode"] = True
        print("Stop requested during recording; discarding the current episode...")
    else:
        print("Stop requested during reset; saving the completed episode...")


def apply_phase_control(name: str, events: dict) -> None:
    """Route controls by phase so reset always requires an explicit Enter."""
    phase = events.get("_phase")
    if name in ("right", "n"):
        if phase in ("ready", "reset"):
            print("Ready/Reset stage: press Enter when ready for the next episode.")
            return
        apply_recording_control("right", events)
    elif name in ("left", "r"):
        if phase not in ("ready", "reset"):
            apply_recording_control("left", events)
    elif name == "enter":
        if phase in ("ready", "reset"):
            print("Enter pressed. Starting the next episode...")
            events["exit_early"] = True
    elif name in ("esc", "q"):
        _safe_stop(events)


def init_debounced_keyboard_listener():
    """Return LeRobot's listener/events contract with key-release debouncing."""
    if keyboard is None or not pynput_can_capture():
        return init_standard_keyboard_listener()

    events = {
        "exit_early": False,
        "rerecord_episode": False,
        "stop_recording": False,
        "_phase": "idle",
    }
    edges = KeyEdgeFilter()

    def on_press(key: object) -> None:
        name = _key_name(key)
        if name is None:
            return
        name = name.lower()
        if not edges.press(name):
            return
        apply_phase_control(name, events)

    def on_release(key: object) -> None:
        name = _key_name(key)
        if name is not None:
            edges.release(name.lower())

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    return listener, events


FRESH_FRAME_MAX_AGE_MS = 200.0
FRESH_FRAME_TIMEOUT_S = 5.0


def wait_for_fresh_frames(
    robot: object,
    max_age_ms: float = FRESH_FRAME_MAX_AGE_MS,
    timeout_s: float = FRESH_FRAME_TIMEOUT_S,
) -> None:
    """Block until each camera's latest frame is at most ``max_age_ms`` old, else raise ``TimeoutError``."""
    cameras = getattr(robot, "cameras", None) or {}
    deadline = time.perf_counter() + float(timeout_s)
    for name, camera in cameras.items():
        while True:
            stamp = getattr(camera, "latest_timestamp", None)
            now = time.perf_counter()
            if stamp is not None and (now - stamp) * 1000.0 <= max_age_ms:
                break
            if now > deadline:
                age = "no frame yet" if stamp is None else f"{(now - stamp) * 1000.0:.0f} ms old"
                raise TimeoutError(
                    f"camera {name!r} delivered no fresh frame within {timeout_s:.1f} s ({age})"
                )
            time.sleep(0.01)


# Frame age each observation waits for before reading the joints; below read_latest's 500 ms.
OBSERVATION_FRAME_MAX_AGE_MS = 400.0
CAMERA_STALL_TIMEOUT_S = 3.0
CAMERA_STALL_REPORT_MS = 150.0


def install_fresh_observation_gate(follower_class) -> Callable[[], None]:
    """Make each observation wait for fresh frames before reading the joints; return the undo function."""
    official_get_observation = follower_class.get_observation

    def get_observation_after_fresh_frames(instance, *args, **kwargs):
        started = time.perf_counter()
        wait_for_fresh_frames(
            instance,
            max_age_ms=OBSERVATION_FRAME_MAX_AGE_MS,
            timeout_s=CAMERA_STALL_TIMEOUT_S,
        )
        waited_ms = (time.perf_counter() - started) * 1000.0
        if waited_ms > CAMERA_STALL_REPORT_MS:
            print(f"[camera] step delayed {waited_ms:.0f} ms waiting for fresh frames", flush=True)
        return official_get_observation(instance, *args, **kwargs)

    follower_class.get_observation = get_observation_after_fresh_frames

    def restore() -> None:
        follower_class.get_observation = official_get_observation

    return restore


def refuse_another_calibration(arm_class, arm: str) -> Callable[[], None]:
    """Make LeRobot refuse an arm whose motors hold another calibration than the profile; return the undo function.

    LeRobot would ask, and ENTER would overwrite the motors, ``c`` the profile.
    """
    official_calibrate = arm_class.calibrate

    def calibrate(instance) -> None:
        require_profile_in_motors(instance.bus, Path(instance.calibration_dir), str(instance.id), arm)

    arm_class.calibrate = calibrate

    def restore() -> None:
        arm_class.calibrate = official_calibrate

    return restore


def keep_the_pose_when_configured(follower_class) -> Callable[[], None]:
    """Make LeRobot's ``configure()`` hold the follower where it is, not at the last command; return the undo function."""
    official_configure = follower_class.configure

    def configure(instance, *args, **kwargs):
        goals_at_the_present_pose(instance.bus)
        return official_configure(instance, *args, **kwargs)

    follower_class.configure = configure

    def restore() -> None:
        follower_class.configure = official_configure

    return restore


def phase_tracked_record_loop(
    official_record_loop,
    *args,
    episode_committer=None,
    episode_guide=None,
    **kwargs,
):
    """Mark the active phase and make reset wait indefinitely for Enter."""
    robot = args[0] if args else kwargs.get("robot")
    events = kwargs.get("events")
    if events is None and len(args) > 1:
        events = args[1]

    if "dataset" in kwargs:
        dataset = kwargs["dataset"]
    else:
        dataset = args[6] if len(args) > 6 else None

    if events is not None:
        events["_phase"] = "recording" if dataset is not None else "reset"

    if dataset is not None and episode_guide is not None:
        instruction = episode_guide.prepare_recording(dataset)
        if len(args) > 9:
            positional = list(args)
            positional[9] = instruction
            args = tuple(positional)
        else:
            kwargs["single_task"] = instruction

    # No time limit: the operator ends both recording and reset.
    if len(args) > 8:
        positional = list(args)
        positional[8] = float("inf")
        args = tuple(positional)
    else:
        kwargs["control_time_s"] = float("inf")

    if dataset is None:
        print("RESET: the completed episode is already saved.")
        if episode_guide is not None:
            current_dataset = episode_committer.current_dataset
            if current_dataset is None:
                raise RuntimeError("Reset entered before any recording dataset was observed")
            print(
                episode_guide.reset_prompt(
                    current_dataset,
                    bool(events and events.get("rerecord_episode")),
                ),
                flush=True,
            )
        else:
            print("Reposition the scene, then press Enter to start the next episode.")

    if (
        dataset is not None
        and episode_guide is not None
        and episode_guide.initial_confirmation_pending
    ):
        events["_phase"] = "ready"
        print(
            "PREVIEW READY: data is NOT recording yet. Confirm top=overhead and wrist=gripper view, "
            "align the leader and follower arms, then press Enter.",
            flush=True,
        )
        preview_kwargs = dict(kwargs)
        preview_args = list(args)
        if len(preview_args) > 6:
            preview_args[6] = None
        else:
            preview_kwargs["dataset"] = None
        wait_for_fresh_frames(robot)
        official_record_loop(*tuple(preview_args), **preview_kwargs)
        episode_guide.confirm_initial_start()
        if events.get("stop_recording"):
            return None
        events["_phase"] = "recording"
    if dataset is not None and episode_guide is not None:
        print(
            f"START Recording episode {int(getattr(dataset, 'num_episodes'))}",
            flush=True,
        )
    wait_for_fresh_frames(robot)
    result = official_record_loop(*args, **kwargs)
    if dataset is not None and episode_committer is not None and events is not None:
        episode_committer.commit_after_recording(dataset, events)
    return result


def main() -> None:
    """Patch LeRobot's recorder (keys, record loop, saves, observations), then run its ``main``."""
    import lerobot.scripts.lerobot_record as lerobot_record

    official_record_loop = lerobot_record.record_loop
    official_log_say = lerobot_record.log_say
    dataset_class = lerobot_record.LeRobotDataset
    official_save_episode = dataset_class.save_episode
    episode_guide = None
    follower_class = None
    official_follower_init = None
    session_path = os.environ.get("RAAG_RECORD_SESSION")
    if session_path:
        payload = json.loads(Path(session_path).read_text(encoding="utf-8"))
        episode_guide = EpisodeSessionGuide(payload)
        motor_models = payload.get("motor_models")
        if motor_models:
            from lerobot.robots.so_follower import SO101Follower

            from ..openvla_oft.deploy.robot_io import install_declared_motor_bus

            follower_class = SO101Follower
            official_follower_init = follower_class.__init__

            def mixed_motor_init(instance, config):
                official_follower_init(instance, config)
                install_declared_motor_bus(instance, motor_models)

            follower_class.__init__ = mixed_motor_init
    episode_committer = ImmediateEpisodeCommit(
        official_save_episode,
        on_committed=(episode_guide.episode_committed if episode_guide else None),
        is_last=(episode_guide.is_last if episode_guide else None),
    )

    def intercepted_save_episode(dataset, *args, **kwargs):
        return episode_committer.intercept_official_save(dataset, *args, **kwargs)

    def guided_log_say(message, *args, **kwargs):
        if episode_guide is not None and str(message).startswith("Recording episode "):
            return None
        return official_log_say(message, *args, **kwargs)

    lerobot_record.init_keyboard_listener = init_debounced_keyboard_listener
    lerobot_record.record_loop = lambda *args, **kwargs: phase_tracked_record_loop(
        official_record_loop,
        *args,
        episode_committer=episode_committer,
        episode_guide=episode_guide,
        **kwargs,
    )
    dataset_class.save_episode = intercepted_save_episode
    lerobot_record.log_say = guided_log_say
    from lerobot.robots.so_follower import SO101Follower as _ObservedFollower
    from lerobot.teleoperators.so_leader import SO101Leader

    restores = [
        install_fresh_observation_gate(_ObservedFollower),
        refuse_another_calibration(_ObservedFollower, "follower"),
        refuse_another_calibration(SO101Leader, "leader"),
        keep_the_pose_when_configured(_ObservedFollower),
    ]
    try:
        lerobot_record.main()
    except WrongMotorCalibration as error:
        raise SystemExit(str(error)) from None
    finally:
        for restore in restores:
            restore()
        dataset_class.save_episode = official_save_episode
        lerobot_record.log_say = official_log_say
        if follower_class is not None and official_follower_init is not None:
            follower_class.__init__ = official_follower_init


if __name__ == "__main__":
    main()
