"""One SO101 rollout on the robot computer: it sends its observations to the inference computer, which answers with the
actions of the frozen OpenVLA-OFT, alone or with RAAG (``deploy``), checks every action and executes it.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..collection.images import image_to_uint8_hwc
from ..remote_access import client_headers, raise_for_server_status, response_timing
from ..so101 import REPO_ROOT, append_jsonl, load_yaml
from .delta_guidance import ACTION_SEMANTICS, DELTA_REFERENCE
from .deploy.robot_io import (
    active_calibration_dir,
    calibration_mismatches,
    frozen_calibration,
    goals_at_the_present_pose,
    install_declared_motor_bus,
    require_profile_in_motors,
)
from .deploy.wire import calibration_identity, encode_png
from .raag_debug_view import debug_view_from_config, save_recall

DEFAULT_CONFIG = REPO_ROOT / "real_robot/configs/evaluation/so101_openvla_oft.yaml"


@dataclass
class GripperCloseGate:
    """Arm once the fingers are open and fire once on a decisive close command."""

    open_command_min_deg: float
    close_command_max_deg: float
    min_travel_deg: float
    armed: bool = False
    cycle_start_deg: float | None = None

    def should_wait(self, target_deg: float, measured_deg: float) -> bool:
        """Return true once per open/close cycle, before the close is dispatched."""
        measured = float(measured_deg)
        # Re-arm on an open command; keep the widest measured opening of the cycle.
        if float(target_deg) >= self.open_command_min_deg:
            if not self.armed or self.cycle_start_deg is None:
                self.cycle_start_deg = measured
            else:
                self.cycle_start_deg = max(self.cycle_start_deg, measured)
            self.armed = True
        cycle_start = measured if self.cycle_start_deg is None else self.cycle_start_deg
        decisive_close = (
            float(target_deg) <= self.close_command_max_deg
            and cycle_start - float(target_deg) >= self.min_travel_deg
        )
        if self.armed and decisive_close:
            self.armed = False
            return True
        return False


@dataclass
class GripperCloseTracker:
    """Recognize both an empty close and contact with an object from encoder motion."""

    start_deg: float
    target_deg: float
    target_tolerance_deg: float
    stable_delta_deg: float
    stable_samples_required: int
    min_travel_deg: float
    previous_deg: float | None = None
    stable_samples: int = 0

    def observe(self, position_deg: float) -> str | None:
        """Return the completion reason, or None while the fingers are still moving."""
        position = float(position_deg)
        if abs(position - self.target_deg) <= self.target_tolerance_deg:
            self.previous_deg = position
            return "target_reached"
        progress = self.start_deg - position
        if (
            self.previous_deg is not None
            and abs(position - self.previous_deg) <= self.stable_delta_deg
            and progress >= self.min_travel_deg
        ):
            self.stable_samples += 1
        else:
            self.stable_samples = 0
        self.previous_deg = position
        if self.stable_samples >= self.stable_samples_required:
            return "contact_stable"
        return None


@dataclass(frozen=True)
class InterpolatedAction:
    """One 10 Hz hardware command derived from a slower policy-target segment."""

    target: np.ndarray
    policy_target: np.ndarray
    substep: int
    substeps: int

    @property
    def completes_policy_step(self) -> bool:
        return self.substep == self.substeps


def interpolate_action_chunk(
    actions: np.ndarray, current_state: np.ndarray, substeps: int
) -> list[InterpolatedAction]:
    """Time-stretch absolute targets without changing their path or endpoints."""
    targets = np.asarray(actions, dtype=np.float64)
    previous = np.asarray(current_state, dtype=np.float64)
    if targets.ndim != 2 or previous.shape != (targets.shape[1],):
        raise ValueError("actions must be (H,D) and current_state must be (D,)")
    if not isinstance(substeps, int) or isinstance(substeps, bool) or substeps < 1:
        raise ValueError("substeps must be a positive integer")
    result: list[InterpolatedAction] = []
    for policy_target in targets:
        start = previous.copy()
        for substep in range(1, substeps + 1):
            fraction = substep / substeps
            target = start + fraction * (policy_target - start)
            result.append(
                InterpolatedAction(
                    target=target,
                    policy_target=policy_target.copy(),
                    substep=substep,
                    substeps=substeps,
                )
            )
        previous = policy_target
    return result


def validate_config(config: dict[str, Any]) -> None:
    """Reject an evaluation config that the discrete-head rollout cannot run."""
    model = config["model"]
    evaluation = config["evaluation"]
    expected = {
        "action_dim": 6,
        "action_chunk_size": 10,
        "num_images_in_input": 2,
        "use_film": True,
        "use_proprio": True,
        "export_image_size": 256,
    }
    errors = [
        f"model.{key} must be {expected_value!r}"
        for key, expected_value in expected.items()
        if model.get(key) != expected_value
    ]
    if model.get("action_representation") != "discrete":
        errors.append("model.action_representation must be 'discrete'")
    if bool(model.get("use_l1_regression")) or bool(model.get("use_diffusion")):
        errors.append("model.use_l1_regression and model.use_diffusion must be false")
    if model.get("action_space") != "delta":
        errors.append("model.action_space must be 'delta'")
    if model.get("action_semantics") != ACTION_SEMANTICS:
        errors.append(f"model.action_semantics must be {ACTION_SEMANTICS!r}")
    if model.get("delta_reference") != DELTA_REFERENCE:
        errors.append(f"model.delta_reference must be {DELTA_REFERENCE!r}")
    open_loop = int(evaluation["open_loop_steps"])
    if not 1 <= open_loop <= int(model["action_chunk_size"]):
        errors.append("evaluation.open_loop_steps must be within the action chunk")
    if int(evaluation["fps"]) != 10:
        errors.append("evaluation.fps must remain 10 Hz to match training")
    interpolation_steps = evaluation.get("action_interpolation_steps", 1)
    if (
        not isinstance(interpolation_steps, int)
        or isinstance(interpolation_steps, bool)
        or interpolation_steps < 1
    ):
        errors.append(
            "evaluation.action_interpolation_steps must be a positive integer"
        )
    for key in (
        "max_camera_frame_age_ms",
        "max_camera_pair_skew_ms",
        "max_inference_state_drift_deg",
    ):
        if float(evaluation.get(key, 0)) <= 0:
            errors.append(f"evaluation.{key} must be positive")
    if int(evaluation.get("max_stale_requeries", -1)) < 0:
        errors.append("evaluation.max_stale_requeries must be non-negative")
    close_sync = evaluation.get("gripper_close_sync", {})
    if not isinstance(close_sync, dict):
        errors.append("evaluation.gripper_close_sync must be a mapping")
    elif close_sync.get("enabled", False):
        positive = (
            "open_command_min_deg",
            "close_command_max_deg",
            "min_travel_deg",
            "target_tolerance_deg",
            "stable_delta_deg",
            "stable_samples",
            "poll_period_s",
            "settle_s",
            "timeout_s",
        )
        for key in positive:
            if float(close_sync.get(key, 0)) <= 0:
                errors.append(f"evaluation.gripper_close_sync.{key} must be positive")
        if float(close_sync.get("close_command_max_deg", 0)) >= float(
            close_sync.get("open_command_min_deg", 0)
        ):
            errors.append(
                "evaluation.gripper_close_sync.close_command_max_deg must be below "
                "open_command_min_deg"
            )
        if float(close_sync.get("timeout_s", 0)) <= float(
            close_sync.get("poll_period_s", 0)
        ):
            errors.append(
                "evaluation.gripper_close_sync.timeout_s must exceed poll_period_s"
            )
    if float(config["safety"].get("delta_tolerance_deg", -1)) < 0:
        errors.append("safety.delta_tolerance_deg must be non-negative")
    raag = config.get("raag", {})
    guidance = raag.get("delta_guidance", {})
    for key in (
        "endpoint_distance_m",
        "reached_error_m",
        "reached_z_error_m",
        "reached_orientation_deg",
        "near_xy_m",
        "orientation_weight",
        "interaction_close_intent_min_drop_deg",
        "gripper_release_distance_m",
        "distant_gripper_open_min_deg",
    ):
        if float(raag.get(key, 0)) <= 0:
            errors.append(f"raag.{key} must be positive")
    interaction_open_loop = int(raag.get("interaction_open_loop", 0))
    if not 1 <= interaction_open_loop <= open_loop:
        errors.append(
            "raag.interaction_open_loop must be within evaluation.open_loop_steps"
        )
    if not close_sync.get("enabled", False):
        errors.append("discrete RAAG requires evaluation.gripper_close_sync")
    for key in ("particles", "branches_per_particle"):
        if int(guidance.get(key, 0)) < 1:
            errors.append(f"raag.delta_guidance.{key} must be positive")
    if float(guidance.get("beta", -1)) < 0:
        errors.append("raag.delta_guidance.beta must be non-negative")
    for key in ("temperature", "energy_scale_m"):
        if float(guidance.get(key, 0)) <= 0:
            errors.append(f"raag.delta_guidance.{key} must be positive")
    if int(guidance.get("top_k", -1)) < 0:
        errors.append("raag.delta_guidance.top_k must be non-negative")
    if str(raag.get("localization", "guidance")) not in {"guidance", "blend"}:
        errors.append("raag.localization must be 'guidance' or 'blend'")
    blend_weight = raag.get("blend_weight")
    if blend_weight is not None and not 0.0 <= float(blend_weight) <= 1.0:
        errors.append("raag.blend_weight must be null or within [0, 1]")
    if float(raag.get("servo_max_step_m", 0.02)) <= 0:
        errors.append("raag.servo_max_step_m must be positive")
    phrases = raag.get("sam3_phrases") or {}
    if not isinstance(phrases, dict) or not all(
        isinstance(phrase, str) and phrase.strip() for phrase in phrases.values()
    ):
        errors.append("raag.sam3_phrases must map object names to non-empty phrases")
    if errors:
        raise ValueError("Invalid SO101 evaluation config:\n- " + "\n- ".join(errors))


def ask_server(server_url: str, route: str, request: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    """The inference computer's answer to a ``/rollout`` or ``/act`` request, with its timing."""
    try:
        import json_numpy
        import requests
    except ImportError as exc:
        raise RuntimeError("Install json-numpy and requests in the lerobot environment") from exc
    response = requests.post(
        f"{server_url.rstrip('/')}/{route}",
        json={"encoded": json_numpy.dumps(request)},
        headers=client_headers(),
        timeout=timeout_s,
    )
    if response.status_code == 400:
        raise RuntimeError(f"inference computer: {response.json().get('error')}")
    raise_for_server_status(response, "action")
    answer = response.json()
    if isinstance(answer, str):
        answer = json_numpy.loads(answer)
    if not isinstance(answer, dict):
        raise RuntimeError(f"the inference computer answered with {type(answer).__name__}")
    answer["server_timing"] = {**response_timing(response.headers), **(answer.pop("timing", None) or {})}
    return answer


def start_rollout(
    server_url: str,
    config: dict[str, Any],
    object_name: str | None,
    observation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Start a rollout on the inference computer: the frozen policy, or with ``object_name`` RAAG, which looks for that
    object in the first overhead image and recalls a success with it.
    """
    request: dict[str, Any] = {
        "config": {key: config[key] for key in ("model", "raag", "evaluation", "safety") if key in config},
        "object": object_name,
    }
    timeout_s = float(config["evaluation"]["request_timeout_s"])
    if object_name is not None:
        assert observation is not None
        request["top_image"] = encode_png(observation["raw_top_image"])
        request["state"] = observation["state"]
        request["calibration"] = calibration_identity()
        timeout_s += float((config.get("raag") or {}).get("sam3_timeout_s", 300.0))
    return ask_server(server_url, "rollout", request, timeout_s)


def request_actions(
    server_url: str,
    rollout: str,
    observation: dict[str, Any],
    instruction: str,
    timeout_s: float,
    discard_previous: bool = False,
) -> dict[str, Any]:
    """The next actions: absolute joint targets in degrees, 10 at most."""
    request = {key: observation[key] for key in ("full_image", "wrist_image", "state")}
    request.update(rollout=rollout, instruction=instruction, discard_previous=discard_previous)
    answer = ask_server(server_url, "act", request, timeout_s)
    actions = np.asarray(answer["actions"], dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 6 or not 1 <= len(actions) <= 10 or not np.isfinite(actions).all():
        raise RuntimeError(f"the inference computer's actions must be 1 to 10 finite joint targets, got {actions.shape}")
    answer["actions"] = actions
    return answer


def validate_action_chunk(
    actions: np.ndarray,
    current_state: np.ndarray,
    config: dict[str, Any],
    allow_prefix: bool = False,
) -> np.ndarray:
    """Reject malformed, non-finite, out-of-envelope, or discontinuous commands."""
    model = config["model"]
    safety = config["safety"]
    expected_shape = (int(model["action_chunk_size"]), int(model["action_dim"]))
    actions = np.asarray(actions, dtype=np.float64)
    current_state = np.asarray(current_state, dtype=np.float64)
    valid_prefix_shape = (
        allow_prefix
        and actions.ndim == 2
        and 1 <= actions.shape[0] <= expected_shape[0]
        and actions.shape[1] == expected_shape[1]
    )
    if actions.shape != expected_shape and not valid_prefix_shape:
        raise ValueError(
            f"Action chunk has shape {actions.shape}, expected "
            f"{'a non-empty prefix of ' if allow_prefix else ''}{expected_shape}"
        )
    if current_state.shape != (expected_shape[1],):
        raise ValueError(
            f"Current state has shape {current_state.shape}, expected {(expected_shape[1],)}"
        )
    if not np.isfinite(actions).all() or not np.isfinite(current_state).all():
        raise ValueError("Action chunk and current state must be finite")
    lower = np.asarray(safety["action_min_deg"], dtype=np.float64)
    upper = np.asarray(safety["action_max_deg"], dtype=np.float64)
    tolerance = float(safety.get("bound_tolerance_deg", 0.0))
    if tolerance < 0:
        raise ValueError("safety.bound_tolerance_deg must be non-negative")
    if np.any(actions < lower - tolerance) or np.any(actions > upper + tolerance):
        bad = np.argwhere(
            (actions < lower - tolerance) | (actions > upper + tolerance)
        )[0]
        raise ValueError(
            f"Action at step {bad[0]}, joint {bad[1]} is outside demonstrated bounds"
        )
    actions = np.clip(actions, lower, upper)
    deltas = np.abs(np.diff(np.vstack([current_state, actions]), axis=0))
    max_delta = np.asarray(safety["max_delta_deg"], dtype=np.float64)
    delta_tolerance = float(safety.get("delta_tolerance_deg", 0.0))
    if np.any(deltas > max_delta + delta_tolerance):
        bad = np.argwhere(deltas > max_delta + delta_tolerance)[0]
        raise ValueError(
            f"Action jump at step {bad[0]}, joint {bad[1]} exceeds the 100 ms safety limit"
        )
    previous = current_state.copy()
    for index in range(len(actions)):
        actions[index] = previous + np.clip(
            actions[index] - previous, -max_delta, max_delta
        )
        previous = actions[index]
    return actions


def clamp_action_chunk(
    actions: np.ndarray, current_state: np.ndarray, max_step_deg: float | None
) -> tuple[np.ndarray, int]:
    """Clamp each absolute command relative to the preceding measured/sent position."""
    actions = np.asarray(actions, dtype=np.float64).copy()
    if max_step_deg is None:
        return actions, 0
    if max_step_deg <= 0:
        raise ValueError("max command step must be positive")
    previous = np.asarray(current_state, dtype=np.float64)
    events = 0
    for index in range(len(actions)):
        bounded = previous + np.clip(
            actions[index] - previous, -max_step_deg, max_step_deg
        )
        events += int(not np.allclose(bounded, actions[index], atol=1e-6))
        actions[index] = bounded
        previous = bounded
    return actions, events


def clamp_action_to_measured(
    action: np.ndarray, measured: np.ndarray, max_step_deg: float | None
) -> tuple[np.ndarray, bool]:
    """Apply the final per-dispatch guard against the latest measured position."""
    action = np.asarray(action, dtype=np.float64)
    if max_step_deg is None:
        return action.copy(), False
    if max_step_deg <= 0:
        raise ValueError("max command step must be positive")
    measured = np.asarray(measured, dtype=np.float64)
    bounded = measured + np.clip(action - measured, -max_step_deg, max_step_deg)
    return bounded, not np.allclose(bounded, action, atol=1e-6)


# How long get_observation is retried while a camera frame is older than LeRobot's limit.
CAMERA_STALL_TIMEOUT_S = 3.0


def _observation_waiting_out_stalls(
    robot: Any, stall_timeout_s: float = CAMERA_STALL_TIMEOUT_S
) -> dict[str, Any]:
    """``robot.get_observation()``, retried while a camera's latest frame is too old."""
    started = time.perf_counter()
    while True:
        try:
            raw = robot.get_observation()
        except TimeoutError:
            if time.perf_counter() - started >= stall_timeout_s:
                raise
            time.sleep(0.02)
            continue
        waited = time.perf_counter() - started
        if waited > 0.05:
            print(f"Camera stalled; got a fresh frame after {waited:.2f} s.", flush=True)
        return raw


def _hardware_observation(
    robot: Any, joint_names: list[str], export_image_size: int
) -> dict[str, Any]:
    raw = _observation_waiting_out_stalls(robot)
    return {
        "full_image": image_to_uint8_hwc(raw["top"], export_image_size),
        "wrist_image": image_to_uint8_hwc(raw["wrist"], export_image_size),
        "raw_top_image": np.asarray(raw["top"], dtype=np.uint8),
        "raw_wrist_image": np.asarray(raw["wrist"], dtype=np.uint8),
        "state": np.asarray(
            [raw[f"{name}.pos"] for name in joint_names], dtype=np.float32
        ),
    }


def _read_joint_state(robot: Any, joint_names: list[str]) -> np.ndarray:
    """Read the calibrated joint state without touching the camera buffers."""
    positions = robot.bus.sync_read("Present_Position")
    return np.asarray([positions[name] for name in joint_names], dtype=np.float32)


def _wait_for_gripper_close(
    robot: Any,
    joint_names: list[str],
    target_deg: float,
    start_deg: float,
    initial_state: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Hold the last command until the gripper reaches its target or stalls on an object."""
    tracker = GripperCloseTracker(
        start_deg=float(start_deg),
        target_deg=float(target_deg),
        target_tolerance_deg=float(config["target_tolerance_deg"]),
        stable_delta_deg=float(config["stable_delta_deg"]),
        stable_samples_required=int(config["stable_samples"]),
        min_travel_deg=float(config["min_travel_deg"]),
    )
    started = time.perf_counter()
    state = np.asarray(initial_state, dtype=np.float64)
    samples = 1
    reason = tracker.observe(float(state[-1]))
    timeout_s = float(config["timeout_s"])
    poll_period_s = float(config["poll_period_s"])
    while reason is None:
        elapsed = time.perf_counter() - started
        if elapsed >= timeout_s:
            raise RuntimeError(
                "Gripper did not finish closing before the lift queue: "
                f"start={start_deg:.2f}, target={target_deg:.2f}, "
                f"measured={state[-1]:.2f} deg after {elapsed:.2f} s"
            )
        time.sleep(min(poll_period_s, timeout_s - elapsed))
        state = _read_joint_state(robot, joint_names)
        samples += 1
        reason = tracker.observe(float(state[-1]))

    settle_s = float(config["settle_s"])
    time.sleep(settle_s)
    final_state = _read_joint_state(robot, joint_names)
    elapsed_s = time.perf_counter() - started
    diagnostic = {
        "reason": reason,
        "start_deg": float(start_deg),
        "target_deg": float(target_deg),
        "completion_deg": float(state[-1]),
        "final_deg": float(final_state[-1]),
        "initial_state_deg": np.asarray(initial_state, dtype=np.float64).tolist(),
        "completion_state_deg": state.tolist(),
        "final_state_deg": final_state.astype(np.float64).tolist(),
        "max_arm_drift_during_hold_deg": float(
            np.max(
                np.abs(
                    final_state[:-1] - np.asarray(initial_state, dtype=np.float64)[:-1]
                )
            )
        ),
        "poll_samples": samples,
        "settle_s": settle_s,
        "extra_hold_s": elapsed_s,
    }
    print(
        "Gripper close synchronized before lift: "
        f"{reason}, {start_deg:.2f} -> {state[-1]:.2f} deg, "
        f"held {elapsed_s:.2f} s",
        flush=True,
    )
    return diagnostic


def _camera_frame_timing(robot: Any) -> dict[str, Any]:
    """Describe the age and inter-camera skew of the frames just returned."""
    checked_at = time.perf_counter()
    timestamps: dict[str, float] = {}
    for name in ("top", "wrist"):
        camera = robot.cameras[name]
        timestamp = getattr(camera, "latest_timestamp", None)
        if timestamp is None:
            raise RuntimeError(f"Camera {name!r} did not expose a capture timestamp")
        timestamps[name] = float(timestamp)
    return {
        "checked_at_perf_s": checked_at,
        "frame_age_ms": {
            name: (checked_at - timestamp) * 1000.0
            for name, timestamp in timestamps.items()
        },
        "pair_skew_ms": abs(timestamps["top"] - timestamps["wrist"]) * 1000.0,
    }


def _hardware(config: dict[str, Any]) -> dict[str, Any]:
    """The follower section of the session's hardware config."""
    return load_yaml(REPO_ROOT / config["robot"]["hardware_config"])["lerobot"]["robot"]


def _require_frozen_calibration(robot: Any, hardware: dict[str, Any], what: str) -> None:
    """Raise unless the robot's calibration is the frozen one the demonstrations used."""
    problems = calibration_mismatches(
        robot.calibration, frozen_calibration(active_calibration_dir(), str(hardware["id"]))
    )
    if problems:
        raise RuntimeError(
            f"{what} differs from the demonstrations:\n- " + "\n- ".join(problems)
        )


def checked_follower(config: dict[str, Any]) -> Any:
    """The (unconnected) LeRobot follower of the hardware config, its calibration verified."""
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    hardware = _hardware(config)
    joint_names = list(config["robot"]["joint_names"])
    cameras = {
        name: OpenCVCameraConfig(
            index_or_path=value["index_or_path"],
            width=int(value["width"]),
            height=int(value["height"]),
            fps=int(value["fps"]),
            fourcc=value.get("fourcc"),
            warmup_s=int(value.get("warmup_s", 1)),
        )
        for name, value in hardware["cameras"].items()
    }
    calibration_dir = active_calibration_dir()
    # Fail before LeRobot looks for a calibration: the frozen one must exist.
    frozen_calibration(calibration_dir, str(hardware["id"]))
    robot_config = SO101FollowerConfig(
        port=str(hardware["port"]),
        id=str(hardware["id"]),
        calibration_dir=calibration_dir,
        cameras=cameras,
        use_degrees=True,
        # Commands are validated before send_action; the driver must not clip them.
        max_relative_target=None,
        disable_torque_on_disconnect=True,
    )
    robot = SO101Follower(robot_config)
    motor_models = hardware.get("motor_models") or dict.fromkeys(joint_names, "sts3215")
    install_declared_motor_bus(robot, motor_models)
    if not robot.calibration:
        raise FileNotFoundError(
            f"LeRobot calibration for robot id {hardware['id']!r} is missing"
        )
    _require_frozen_calibration(robot, hardware, "LeRobot loaded a calibration that")
    return robot


def _open_cameras_side_by_side(robot: Any) -> None:
    """Open both cameras in parallel."""
    import threading

    failures: list[BaseException] = []

    def open_camera(camera: Any) -> None:
        try:
            camera.connect()
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller's thread below
            failures.append(exc)

    threads = [
        threading.Thread(target=open_camera, args=(camera,), name=f"open-{name}", daemon=True)
        for name, camera in robot.cameras.items()
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        while thread.is_alive():  # short joins keep Ctrl+C responsive on Windows
            thread.join(0.2)
    if failures:
        raise failures[0]


def _close_partial_connection(robot: Any) -> None:
    """Close whatever a failed connection opened, so a retry finds the port and cameras free."""
    for camera in robot.cameras.values():
        try:
            if camera.is_connected:
                camera.disconnect()
        except Exception:  # noqa: BLE001 - nothing more to do with a failing camera
            pass
    try:
        if robot.bus.is_connected:
            robot.bus.disconnect(True)
    except Exception:  # noqa: BLE001 - nor with a failing bus
        pass


def connect_session_robot(config: dict[str, Any]) -> Any:
    """Connect the arm and both cameras once for a session; torque is released between rollouts."""
    robot = checked_follower(config)
    try:
        robot.bus.connect()
        require_profile_in_motors(robot.bus, active_calibration_dir(), str(_hardware(config)["id"]))
        _open_cameras_side_by_side(robot)
        goals_at_the_present_pose(robot.bus)
        robot.configure()
        robot.bus.disable_torque()
    except BaseException:
        _close_partial_connection(robot)
        raise
    return robot


def _hold_present_pose(robot: Any) -> None:
    """Enable torque holding the measured pose (the goal registers still hold the last command)."""
    present = robot.bus.sync_read("Present_Position")
    robot.bus.sync_write("Goal_Position", present)
    robot.bus.enable_torque()


def _release_session_robot(robot: Any) -> None:
    """Release torque and keep the connection; on failure disconnect and re-raise."""
    try:
        robot.bus.disable_torque()
    except Exception:
        try:
            robot.disconnect()
        except Exception:  # noqa: BLE001 - the release failure is the one to report
            pass
        raise


def save_policy_query_images(
    directory: Path, query_index: int, observation: dict[str, Any]
) -> dict[str, str]:
    """Save the exact RGB arrays and query-state anchor sent to the server."""
    import cv2

    directory.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}
    for camera, key in (("top", "full_image"), ("wrist", "wrist_image")):
        image = np.asarray(observation[key], dtype=np.uint8)
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"{key} must be RGB HWC, got {image.shape}")
        path = directory / f"{camera}_{query_index:04d}.png"
        if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
            raise RuntimeError(f"Failed to save policy input image: {path}")
        saved[camera] = str(path)
    metadata_path = directory / f"query_{query_index:04d}.json"
    metadata_path.write_text(
        json.dumps(
            {
                "state_deg": np.asarray(
                    observation["state"], dtype=np.float64
                ).tolist(),
                "top": saved["top"],
                "wrist": saved["wrist"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    saved["metadata"] = str(metadata_path)
    return saved


def run_mode(localization: str | None) -> str:
    """Log name of a rollout: the direct policy (None) or RAAG with its localization operator."""
    if localization is None:
        return "oft_direct"
    return "oft_raag_blend" if localization == "blend" else "oft_raag_localize"


def run_hardware(
    config: dict[str, Any],
    server_url: str,
    instruction: str,
    robot: Any,
    object_name: str | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> Path:
    """One rollout on the session robot from ``connect_session_robot``.

    ``object_name``: the object of the instruction, for RAAG; None runs the frozen policy alone.
    The robot stays connected with its torque released afterwards. ``stop_requested`` is
    polled before every command; True ends the rollout through the same cleanup as
    reaching ``max_steps``.
    """
    evaluation = config["evaluation"]
    joint_names = list(config["robot"]["joint_names"])
    period = 1.0 / float(evaluation["fps"])
    max_steps = int(evaluation["max_steps"])
    interpolation_steps = int(evaluation.get("action_interpolation_steps", 1))
    export_image_size = int(config["model"]["export_image_size"])
    max_command_step = config["safety"].get("max_command_step_deg")
    max_command_step = None if max_command_step is None else float(max_command_step)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raag = config.get("raag") or {}
    run_prefix = run_mode(None if object_name is None else str(raag.get("localization", "guidance")))
    dashboard = None if object_name is None else debug_view_from_config(raag.get("visualization"))
    log_path = REPO_ROOT / evaluation["log_root"] / f"{run_prefix}_{timestamp}.jsonl"
    frame_dir = REPO_ROOT / evaluation["log_root"] / f"{run_prefix}_{timestamp}_frames"
    save_query_frames = bool(evaluation.get("save_query_frames", True))
    max_frame_age_ms = float(evaluation["max_camera_frame_age_ms"])
    max_camera_skew_ms = float(evaluation["max_camera_pair_skew_ms"])
    max_inference_drift_deg = float(evaluation["max_inference_state_drift_deg"])
    max_stale_requeries = int(evaluation["max_stale_requeries"])
    close_sync = dict(evaluation.get("gripper_close_sync") or {})
    close_sync_enabled = bool(close_sync.get("enabled", False))
    close_gate = (
        GripperCloseGate(
            open_command_min_deg=float(close_sync["open_command_min_deg"]),
            close_command_max_deg=float(close_sync["close_command_max_deg"]),
            min_travel_deg=float(close_sync["min_travel_deg"]),
        )
        if close_sync_enabled
        else None
    )
    close_gate_initialized = False
    action_queue: list[InterpolatedAction] = []
    query_index = 0
    dispatch_step = 0
    step = 0
    try:
        _hold_present_pose(robot)
        first_observation = (
            None if object_name is None else _hardware_observation(robot, joint_names, export_image_size)
        )
        recalled = start_rollout(server_url, config, object_name, first_observation)
        rollout = recalled["rollout"]
        if object_name is not None:
            save_recall(frame_dir, first_observation["raw_top_image"], recalled)
            if dashboard is not None:
                dashboard.show_recall(first_observation["raw_top_image"], recalled, frame_dir)
        while step < max_steps:
            if stop_requested is not None and stop_requested():
                break
            observation = _hardware_observation(robot, joint_names, export_image_size)
            query_ms = None
            query_images = None
            query_attempts: list[dict[str, Any]] = []
            camera_timing = None
            inference_state_drift = None
            validation_delta_clamp_events = 0
            raag_diagnostic = None
            dispatch_state = observation["state"]
            if not action_queue:
                stale_requeries = 0
                while True:
                    camera_timing = _camera_frame_timing(robot)
                    frame_ages = camera_timing["frame_age_ms"]
                    if max(frame_ages.values()) > max_frame_age_ms:
                        raise RuntimeError(
                            f"Policy camera frame is stale: {frame_ages} ms "
                            f"(limit {max_frame_age_ms} ms)"
                        )
                    if camera_timing["pair_skew_ms"] > max_camera_skew_ms:
                        raise RuntimeError(
                            f"Top/wrist frames differ by {camera_timing['pair_skew_ms']:.1f} ms "
                            f"(limit {max_camera_skew_ms} ms)"
                        )
                    query_images = (
                        save_policy_query_images(frame_dir, query_index, observation)
                        if save_query_frames
                        else None
                    )
                    query_start = time.perf_counter()
                    answer = request_actions(
                        server_url,
                        rollout,
                        observation,
                        instruction,
                        float(evaluation["request_timeout_s"]),
                        discard_previous=stale_requeries > 0,
                    )
                    query_ms = (time.perf_counter() - query_start) * 1000.0
                    dispatch_state = _read_joint_state(robot, joint_names)
                    inference_state_drift = np.abs(
                        dispatch_state - observation["state"]
                    )
                    stale = (
                        float(np.max(inference_state_drift)) > max_inference_drift_deg
                    )
                    query_attempts.append(
                        {
                            "query_index": query_index,
                            "query_ms": query_ms,
                            # the inference computer's own time and GPU; query_ms adds the network
                            "server_timing": answer["server_timing"],
                            "query_images": query_images,
                            "camera_frame_age_ms_at_query": frame_ages,
                            "camera_pair_skew_ms": camera_timing["pair_skew_ms"],
                            "state_drift_during_inference_deg": inference_state_drift.tolist(),
                            "accepted": not stale,
                        }
                    )
                    query_index += 1
                    if not stale:
                        break
                    if stale_requeries >= max_stale_requeries:
                        raise RuntimeError(
                            "Arm continued moving while inference was in flight: "
                            f"drift={inference_state_drift.tolist()} deg"
                        )
                    stale_requeries += 1
                    print(
                        "Discarding stale policy chunk and querying a fresh frame: "
                        f"state drift={inference_state_drift.tolist()} deg",
                        flush=True,
                    )
                    observation = _hardware_observation(
                        robot, joint_names, export_image_size
                    )
                selected_actions, raag_diagnostic = answer["actions"], answer["diagnostic"]
                validated = validate_action_chunk(
                    np.asarray(selected_actions),
                    dispatch_state,
                    config,
                    allow_prefix=True,
                )
                validation_delta_clamp_events = int(
                    np.sum(
                        np.any(
                            ~np.isclose(validated, selected_actions, atol=1e-6),
                            axis=1,
                        )
                    )
                )
                selected_actions, clamp_events = clamp_action_chunk(
                    validated, dispatch_state, max_command_step
                )
                if len(selected_actions) == 0:
                    raise RuntimeError(
                        "delta decoder selected an empty action prefix"
                    )
                print(f"Delta action selection: {raag_diagnostic}", flush=True)
                if dashboard is not None:
                    dashboard.show_decision(observation["raw_top_image"], answer, frame_dir)
                remaining_policy_steps = max_steps - step
                selected_actions = np.asarray(selected_actions)[:remaining_policy_steps]
                action_queue.extend(
                    interpolate_action_chunk(
                        selected_actions, dispatch_state, interpolation_steps
                    )
                )
            queued_action = action_queue.pop(0)
            planned_action = queued_action.target
            action, send_clamped = clamp_action_to_measured(
                planned_action, dispatch_state, max_command_step
            )
            command = {
                f"{name}.pos": float(value)
                for name, value in zip(joint_names, action, strict=True)
            }
            if close_gate is not None and not close_gate_initialized:
                close_gate.armed = (
                    float(dispatch_state[-1]) >= close_gate.open_command_min_deg
                )
                if close_gate.armed:
                    close_gate.cycle_start_deg = float(dispatch_state[-1])
                close_gate_initialized = True
            synchronize_close = close_gate is not None and close_gate.should_wait(
                float(action[-1]), float(dispatch_state[-1])
            )
            send_start = time.perf_counter()
            camera_frame_age_at_dispatch = None
            if camera_timing is not None:
                elapsed_since_check_ms = (
                    send_start - camera_timing["checked_at_perf_s"]
                ) * 1000.0
                camera_frame_age_at_dispatch = {
                    name: age + elapsed_since_check_ms
                    for name, age in camera_timing["frame_age_ms"].items()
                }
                print(
                    "Policy query accepted: "
                    f"inference={query_ms:.1f} ms, "
                    f"frame age at dispatch={camera_frame_age_at_dispatch}, "
                    f"max state drift={float(np.max(inference_state_drift)):.2f} deg",
                    flush=True,
                )
            sent = robot.send_action(command)
            sent_array = np.asarray([sent[f"{name}.pos"] for name in joint_names])
            if not np.allclose(sent_array, action, atol=1e-6):
                raise RuntimeError(
                    "LeRobot did not send the exact validated absolute action"
                )
            # Dwell one control period after each send.
            remaining = period - (time.perf_counter() - send_start)
            if remaining > 0:
                time.sleep(remaining)
            measured_after_array = _read_joint_state(robot, joint_names)
            measured_after = measured_after_array.tolist()
            close_sync_diagnostic = None
            if synchronize_close:
                close_cycle_start = (
                    float(dispatch_state[-1])
                    if close_gate is None or close_gate.cycle_start_deg is None
                    else float(close_gate.cycle_start_deg)
                )
                close_sync_diagnostic = _wait_for_gripper_close(
                    robot,
                    joint_names,
                    float(action[-1]),
                    close_cycle_start,
                    measured_after_array,
                    close_sync,
                )
            append_jsonl(
                log_path,
                {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "step": dispatch_step,
                    "policy_step": step,
                    "policy_action_target_deg": queued_action.policy_target.tolist(),
                    "interpolation_substep": queued_action.substep,
                    "interpolation_substeps": queued_action.substeps,
                    "instruction": instruction,
                    "state_deg": observation["state"].tolist(),
                    "dispatch_state_deg": dispatch_state.tolist(),
                    "inference_state_drift_deg": (
                        inference_state_drift.tolist()
                        if inference_state_drift is not None
                        else None
                    ),
                    "planned_action_deg": planned_action.tolist(),
                    "action_deg": action.tolist(),
                    "measured_after_deg": measured_after,
                    "query_ms": query_ms,
                    "query_images": query_images,
                    "query_attempts": query_attempts or None,
                    "camera_frame_age_ms_at_dispatch": camera_frame_age_at_dispatch,
                    "validation_delta_clamp_events": validation_delta_clamp_events,
                    "raag": raag_diagnostic,
                    "command_clamp_events": clamp_events if query_ms is not None else 0,
                    "send_clamped_to_measured_state": send_clamped,
                    "gripper_close_sync": close_sync_diagnostic,
                },
            )
            dispatch_step += 1
            if queued_action.completes_policy_step:
                step += 1
    finally:
        _release_session_robot(robot)
    return log_path

