"""One rollout on the inference computer: an observation of the robot in, the actions to execute out.

The frozen policy alone answers with its most probable actions. With RAAG, ``raag_controller`` recalls a relation from the
memory on the first overhead image, and guides the policy's actions toward it. The robot computer checks every action and
executes it (``evaluate_so101``).
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from raag import paths

from ...so101 import memory_metadata
from ..delta_guidance import ACTION_SEMANTICS, DELTA_REFERENCE, map_delta_trajectory
from .wire import calibration_identity, decode_png, encode_png

# ---- what this computer holds ------------------------------------------------------------------------------------- #


def memories() -> dict[str, dict[str, int]]:
    """The memories here: tag -> object -> number of successes."""
    found: dict[str, dict[str, int]] = {}
    for folder in sorted(Path(paths.path("SO101_MEMORY")).glob("*/train/*")):
        count = sum(re.fullmatch(r"mem\d+_eid\d+", path.stem) is not None for path in folder.glob("mem*.npz"))
        if count:
            found.setdefault(folder.parent.parent.name, {})[folder.name] = count
    return found


def require_calibration(robot: dict[str, str] | None) -> None:
    """Refuse a robot whose calibration is not the one here: RAAG's geometry would be that of another setup."""
    here = calibration_identity()
    if here is None:
        raise RuntimeError("the inference computer has no calibration: copy real_robot/outputs/calibration_data to it")
    if robot != here:
        raise RuntimeError(
            f"the robot computer's calibration ({(robot or {}).get('profile')}) is not the one on the inference computer "
            f"({here['profile']}): replace real_robot/outputs/calibration_data there by the robot computer's"
        )


# ---- what the robot computer's dashboard shows ----------------------------------------------------------------------- #


def _video_frames(video: Path, indices: tuple[int, ...]) -> list[np.ndarray]:
    """RGB frames of a converted memory's own video (its episode is simulated)."""
    import cv2

    frames: dict[int, np.ndarray] = {}
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(f"cannot open the memory's video {video}")
    try:
        for index in range(max(indices) + 1):
            ok, bgr = capture.read()
            if not ok:
                raise IndexError(f"{video.name} has no frame {index}")
            if index in indices:
                frames[index] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()
    return [frames[index] for index in indices]


def _pixel(controller, point: np.ndarray) -> list[float]:
    return np.asarray(controller.annotator.project_to_image(point), dtype=float).tolist()


def first_view(controller, state: np.ndarray) -> dict[str, Any]:
    """The first frame's mask, the gripper and the recalled target in it; and the recalled memory, if it can be shown."""
    current = np.asarray(controller.annotator.base_to_tool(state)[:3, 3], dtype=np.float64)
    return {
        "mask": encode_png(controller.mask),
        "current_eef_xyz": current.tolist(),
        "current_pixel": _pixel(controller, current),
        "target_pixel": _pixel(controller, controller.target_xyz),
        "memory": _shown(memory_view, controller),
    }


def memory_view(controller) -> dict[str, Any]:
    """The recalled memory, whose recording the robot computer may have."""
    target = controller.target
    path = Path(controller.bank.paths[int(target["sample"])])
    frames = (int(target["matched_frame"]), int(target["endpoint_frame"]))
    with np.load(path, allow_pickle=False) as memory:
        metadata = memory_metadata(memory) if "metadata" in memory.files else {}
        view: dict[str, Any] = {
            "name": path.name,
            "episode": int(np.asarray(memory["episode_id"]).item()),
            "frames": list(frames),
            "grips": [np.asarray(memory["grip_uv"][frame], dtype=float).tolist() for frame in frames],
            "endpoint_eef_xyz": np.asarray(memory["eef_pose"][frames[1], :3], dtype=float).tolist(),
        }
    with np.load(path.with_name(f"{path.stem}_mask.npz"), allow_pickle=False) as masks:
        view["masks"] = [encode_png(mask) for mask in masks["obj"][list(frames)]]
    cross_domain = metadata.get("cross_domain")
    if cross_domain is not None:
        view["source"] = cross_domain.get("source_bank", "sim") if isinstance(cross_domain, dict) else "sim"
        video = path.with_name(f"{path.stem}_raw.mp4")
        view["images"] = [encode_png(frame) for frame in _video_frames(video, frames)]
    else:
        view["recording"] = metadata.get("recording")
    return view


def decision_view(controller, state: np.ndarray, actions: np.ndarray) -> dict[str, Any]:
    """The tool's path over the selected actions, in the base frame and in the overhead image."""
    current = np.asarray(controller.annotator.base_to_tool(state)[:3, 3], dtype=np.float64)
    path = [np.asarray(controller.annotator.base_to_tool(action)[:3, 3], dtype=np.float64) for action in actions]
    return {
        "query_count": int(controller.query_count),
        "current_eef_xyz": current.tolist(),
        "target_eef_xyz": np.asarray(controller.target_xyz, dtype=float).tolist(),
        "object_ground_xy": np.asarray(controller.object_ground_xy, dtype=float).tolist(),
        "guided_eef_path": [point.tolist() for point in path],
        "current_pixel": _pixel(controller, current),
        "target_pixel": _pixel(controller, controller.target_xyz),
        "path_pixels": [_pixel(controller, point) for point in path],
    }


def _shown(view, *args) -> dict[str, Any] | None:
    """A view, or None if it fails: what is only shown never stops the arm."""
    try:
        return view(*args)
    except Exception as exc:  # noqa: BLE001
        print(f"[RAAG] nothing to show for this step: {type(exc).__name__}: {exc}", flush=True)
        return None


# ---- the rollout ------------------------------------------------------------------------------------------------------ #


def checked_logits(payload: dict[str, Any]) -> dict[str, Any]:
    """The policy's answer, if it is what the decoding reads: the scores of 10 x 6 action tokens, and their values."""
    for key, expected in (
        ("action_semantics", ACTION_SEMANTICS),
        ("action_space", "delta"),
        ("delta_reference", DELTA_REFERENCE),
    ):
        if payload.get(key) != expected:
            raise RuntimeError(f"the policy's {key} is {payload.get(key)!r}, not {expected!r}")
    logits = np.asarray(payload["action_bin_logits"], dtype=np.float64)
    values = np.asarray(payload["action_bin_values"], dtype=np.float64)
    if logits.ndim != 3 or logits.shape[:2] != (10, 6) or logits.shape[2] < 2:
        raise RuntimeError(f"the policy's logits must be (10, 6, bins), got {logits.shape}")
    if values.shape != (6, logits.shape[2]):
        raise RuntimeError(f"the policy's bin values must be (6, {logits.shape[2]}), got {values.shape}")
    if not np.isfinite(logits).all() or not np.isfinite(values).all():
        raise RuntimeError("the policy's logits and bin values must be finite")
    return {**payload, "action_bin_logits": logits, "action_bin_values": values}


class Rollout:
    """The policy of one rollout, with RAAG if the request names an object.

    Args:
        policy: the frozen policy (``discrete_policy.SO101DiscretePolicy``).
        request: ``config``, the evaluation config of the rollout's arm; with RAAG also ``object``, the one that the
            instruction names, ``top_image``, the first overhead image (``encode_png``), ``state``, the joints, and
            ``calibration``, the robot computer's (``calibration_identity``).
        sam3_url: the ``/segment`` of the SAM 3 server on this computer.
    """

    def __init__(self, policy: Any, request: dict[str, Any], sam3_url: str):
        self.policy = policy
        config = request["config"]
        self.safety = config["safety"]
        self.open_loop = int(config["evaluation"]["open_loop_steps"])
        self.controller = None
        self.details: dict[str, Any] | None = None
        self.view: dict[str, Any] | None = None
        self._before: dict[str, Any] = {}
        if request.get("object") is None:
            return
        require_calibration(request.get("calibration"))
        from ..raag_controller import SO101RaagLocalizeController

        controller = SO101RaagLocalizeController.from_config(config, str(request["object"]), sam3_url)
        state = np.asarray(request["state"], dtype=np.float32)
        self.details = controller.initialize({"raw_top_image": decode_png(request["top_image"]), "state": state})
        self.view = _shown(first_view, controller, state.astype(np.float64))
        self.controller = controller

    def act(self, request: dict[str, Any]) -> dict[str, Any]:
        """The actions for one observation.

        ``discard_previous`` in the request: the robot moved while the last answer was on its way and executed none of
        it, so this decision starts from the state before that one.
        """
        if self.controller is not None:
            if request.get("discard_previous"):
                self.controller.restore(self._before)
            self._before = self.controller.decision_state()
        state = np.asarray(request["state"], dtype=np.float32)
        started = time.perf_counter()
        logits = checked_logits(
            self.policy.predict_action_logits(
                request["full_image"], request["wrist_image"], state, str(request["instruction"])
            )
        )
        answered = time.perf_counter()
        view = None
        if self.controller is None:
            actions, diagnostic = self._most_probable(logits, state)
            decided = time.perf_counter()
        else:
            actions, diagnostic = self.controller.select_delta_logits(logits, state, self.safety)
            decided = time.perf_counter()
            view = _shown(decision_view, self.controller, state.astype(np.float64), actions)
        return {
            "actions": np.asarray(actions, dtype=np.float64),
            "diagnostic": diagnostic,
            "view": view,
            "timing": {"policy_ms": (answered - started) * 1000.0, "decision_ms": (decided - answered) * 1000.0},
        }

    def _most_probable(self, logits: dict[str, Any], state: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """The frozen policy alone: its most probable actions inside the joint envelope."""
        decoded = map_delta_trajectory(
            logits["action_bin_logits"],
            logits["action_bin_values"],
            state,
            np.asarray(self.safety["action_min_deg"], dtype=np.float64),
            np.asarray(self.safety["action_max_deg"], dtype=np.float64),
            np.asarray(self.safety["max_delta_deg"], dtype=np.float64),
        )
        greedy = decoded.raw_greedy_token_indices
        return decoded.absolute_actions[: self.open_loop], {
            "mode": "direct_vla_delta_constrained_map",
            "action_semantics": ACTION_SEMANTICS,
            "delta_reference": DELTA_REFERENCE,
            "query_state_deg": state.tolist(),
            "delta_actions_deg": decoded.delta_actions.tolist(),
            "token_indices": decoded.token_indices.tolist(),
            "raw_greedy_token_indices": None if greedy is None else greedy.tolist(),
            "constrained_token_count": decoded.constrained_token_count,
            "policy_log_probability": decoded.policy_log_probability,
        }


def main() -> None:
    """Print what RAAG has on this computer."""
    for tag, objects in memories().items():
        print(f"  memory {tag}: " + ", ".join(f"{name} {count}" for name, count in objects.items()))
    if not memories():
        print(f"  no memory in {paths.path('SO101_MEMORY')}: only the frozen policy can run")
    calibration = calibration_identity()
    print(f"  calibration: {calibration['profile']}" if calibration else "  no calibration: only the frozen policy can run")


if __name__ == "__main__":
    main()
