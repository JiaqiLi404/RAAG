"""RAAG localization on the SO101 with the frozen discrete OFT policy; it runs on the inference computer (``deploy``).

SAM 3 finds the instructed object in the first top-camera frame, geometric retrieval picks a
successful pre-contact relation and retargets it to that object, and the policy's own targets
are steered toward it until the pre-contact pose is reached; the policy then finishes the
grasp and transport. No memory action is executed. Two operators:

* ``guidance`` -- a particle posterior over the discrete tokens, tilted toward the recalled pose.
* ``blend`` -- the policy's tool positions blended with a clipped servo step toward the recalled
  pose, ``p' = (1 - c) p_policy + c (p_now + (h + 1) u)``, ``c = s_init * s_frame``, back to
  joints by inverse kinematics.

The gripper stays the policy's; only a close far from the object is suppressed.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from raag import paths
from raag.core.embodiment import SO101, set_profile
from raag.core.geometry import dxy_world, dxyz_of, eef_xyz_from_dxyz, quat_angle, rotate_quat_world_z
from raag.memory.bank import MemoryBank
from raag.method.localize import LocalizeIndex, grasp_endpoint, gripper_grasp_dist
from real_robot.kinematics import SO101Kinematics, quat_wxyz
from real_robot.openvla_oft.delta_guidance import (
    ACTION_SEMANTICS,
    DELTA_REFERENCE,
    DeltaGuidanceConfig,
    constrained_map_token_paths,
    guide_delta_trajectory,
    map_delta_trajectory,
)
from real_robot.openvla_oft.deploy.robot_io import active_calibration_dir
from real_robot.perception.annotate import SO101Annotator
from real_robot.perception.sam3_tracker import portable_segmenter_fingerprint
from real_robot.remote_access import client_headers, raise_for_server_status, response_timing
from real_robot.so101 import TRACK_PHRASES, estimator_identity, memory_metadata

LOCALIZATION_OPERATORS = ("guidance", "blend")
# LocalizeIndex retrieval weights and acceptance margin used on the SO101 bank.
RETRIEVAL_WEIGHTS = {"dxyz": 1.0, "iou": 0.4, "elong": 0.8, "orient": 0.5}
RETRIEVAL_MARGIN = 1.15


def _token_list(indices: np.ndarray | None, count: int | None = None) -> list | None:
    """Token indices as a list (only the first ``count`` horizons when given), or None."""
    if indices is None:
        return None
    return (indices if count is None else indices[:count]).tolist()


def _decode_mask(value: str) -> np.ndarray:
    import cv2

    encoded = np.frombuffer(base64.b64decode(value), dtype=np.uint8)
    mask = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError("SAM3 service returned an invalid mask PNG")
    return mask > 0


def request_first_frame_candidates(
    server_url: str,
    image: np.ndarray,
    phrase: str,
    timeout_s: float,
    max_candidates: int = 5,
) -> dict[str, Any]:
    """Every SAM 3 instance of `phrase` in the first frame (geometry picks among them)."""
    import cv2
    import requests

    rgb = np.asarray(image, dtype=np.uint8)
    ok, encoded = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95]
    )
    if not ok:
        raise RuntimeError("failed to encode first top-camera frame")
    response = requests.post(
        server_url,
        json={
            "image_jpeg_base64": base64.b64encode(encoded.tobytes()).decode("ascii"),
            "phrase": phrase,
            "max_candidates": int(max_candidates),
        },
        headers=client_headers(),
        timeout=timeout_s,
    )
    raise_for_server_status(response, "SAM3")
    payload = response.json()
    if payload.get("error"):
        raise RuntimeError(f"SAM3 server rejected the frame: {payload['error']}")
    payload["server_timing"] = response_timing(response.headers)
    decoded = []
    for raw_candidate in payload.get("candidates", []):
        candidate = dict(raw_candidate)
        encoded_mask = candidate.pop("mask_png_base64")
        candidate["mask"] = _decode_mask(encoded_mask)
        decoded.append(candidate)
    payload["candidates"] = decoded
    return payload


def eef_pose_for_joints(annotator: SO101Annotator, joints: np.ndarray) -> np.ndarray:
    """Calibrated SO101 tool pose of one joint vector, as xyz + wxyz."""
    transform = annotator.base_to_tool(np.asarray(joints, dtype=np.float64))
    return np.concatenate([transform[:3, 3], quat_wxyz(transform[:3, :3])])


def eef_poses_for_joints(annotator: SO101Annotator, joints: np.ndarray) -> np.ndarray:
    """``eef_pose_for_joints`` of every row, ``(N, 7)``."""
    tools = annotator.base_to_tools(joints)
    return np.asarray([np.concatenate([tool[:3, 3], quat_wxyz(tool[:3, :3])]) for tool in tools])


def relation_for_joints(
    annotator: SO101Annotator,
    joints: np.ndarray,
    object_ground_xy: np.ndarray,
    table_z: float,
) -> np.ndarray:
    """Gripper-frame object relation of one absolute SO101 joint target."""
    return dxyz_of(eef_pose_for_joints(annotator, joints), object_ground_xy, table_z)


class SO101RaagLocalizeController:
    """Retrieval on the first frame, then guided selection of the policy's approach prefix."""

    def __init__(
        self,
        object_name: str,
        sam3_server_url: str,
        *,
        memory_tag: str = "v1",
        memory_split: str = "train",
        endpoint_distance_m: float = 0.04,
        reached_error_m: float = 0.04,
        reached_z_error_m: float = 0.015,
        reached_orientation_deg: float = 50.0,
        min_improvement_m: float = 0.001,
        localize_horizon: int = 10,
        direct_open_loop: int = 10,
        interaction_open_loop: int = 5,
        interaction_close_command_max_deg: float = 20.0,
        interaction_close_intent_min_drop_deg: float = 5.0,
        gripper_release_distance_m: float = 0.02,
        distant_gripper_open_min_deg: float = 25.0,
        sam3_timeout_s: float = 300.0,
        near_xy_m: float = 0.05,
        orientation_weight: float = 0.05,
        delta_guidance: dict[str, Any] | None = None,
        localization: str = "guidance",
        blend_weight: float | None = None,
        servo_max_step_m: float = 0.02,
        allow_cross_domain_bank: bool = False,
        sam3_phrase: str | None = None,
    ):
        if object_name not in TRACK_PHRASES:
            raise ValueError(f"RAAG has no memory/prompt for object {object_name!r}")
        # The first-frame SAM 3 phrase: the one a native memory was built with (below); for a converted one, which
        # records none, raag.sam3_phrases, else TRACK_PHRASES.
        self.sam3_phrase = str(sam3_phrase or TRACK_PHRASES[object_name]).strip()
        if not self.sam3_phrase:
            raise ValueError("sam3_phrase must not be empty")
        if localization not in LOCALIZATION_OPERATORS:
            raise ValueError(
                f"localization must be one of {LOCALIZATION_OPERATORS}, got {localization!r}"
            )
        self.localization = localization
        # None: the retrieval confidence c = s_init * s_frame; a number fixes the weight.
        self.blend_weight = None if blend_weight is None else float(blend_weight)
        if self.blend_weight is not None and not 0.0 <= self.blend_weight <= 1.0:
            raise ValueError("blend_weight must be within [0, 1] or None")
        # Longest servo step per policy target, in metres.
        self.servo_max_step_m = float(servo_max_step_m)
        if self.servo_max_step_m <= 0.0:
            raise ValueError("servo_max_step_m must be positive")
        self.object_name = object_name
        self.sam3_server_url = sam3_server_url
        self.endpoint_distance_m = float(endpoint_distance_m)
        self.reached_error_m = float(reached_error_m)
        self.reached_z_error_m = float(reached_z_error_m)
        self.reached_orientation_rad = float(np.deg2rad(reached_orientation_deg))
        if (
            self.reached_error_m <= 0.0
            or self.reached_z_error_m <= 0.0
            or self.reached_orientation_rad <= 0.0
        ):
            raise ValueError("RAAG pose-reached tolerances must be positive")
        self.min_improvement_m = float(min_improvement_m)
        self.localize_horizon = int(localize_horizon)
        self.direct_open_loop = int(direct_open_loop)
        self.interaction_open_loop = int(interaction_open_loop)
        if not 1 <= self.interaction_open_loop <= self.direct_open_loop:
            raise ValueError(
                "interaction_open_loop must be within [1, direct_open_loop]"
            )
        self.interaction_close_command_max_deg = float(
            interaction_close_command_max_deg
        )
        if self.interaction_close_command_max_deg < 0.0:
            raise ValueError("interaction_close_command_max_deg must be non-negative")
        self.interaction_close_intent_min_drop_deg = float(
            interaction_close_intent_min_drop_deg
        )
        if self.interaction_close_intent_min_drop_deg <= 0.0:
            raise ValueError("interaction_close_intent_min_drop_deg must be positive")
        self.gripper_release_distance_m = float(gripper_release_distance_m)
        self.distant_gripper_open_min_deg = float(distant_gripper_open_min_deg)
        if self.gripper_release_distance_m <= 0.0:
            raise ValueError("gripper_release_distance_m must be positive")
        if self.distant_gripper_open_min_deg <= 0.0:
            raise ValueError("distant_gripper_open_min_deg must be positive")
        self.sam3_timeout_s = float(sam3_timeout_s)
        self.near_xy_m = float(near_xy_m)
        self.orientation_weight = float(orientation_weight)
        self.delta_guidance = dict(delta_guidance or {})

        # A bank converted from simulation (convert_sim_bank) is used only when the run admits it.
        self.allow_cross_domain_bank = bool(allow_cross_domain_bank)
        self.compatibility_overrides: list[str] = []

        set_profile(SO101)
        profile_dir = active_calibration_dir().parent
        self.annotator = SO101Annotator(profile_dir)
        self.kinematics = None
        if self.localization == "blend":
            self.kinematics = SO101Kinematics(self.annotator)
        self.bank = MemoryBank(
            tag=memory_tag,
            split=memory_split,
            root=paths.path("SO101_MEMORY"),
        )
        self.bank.paths = [
            path
            for path in self.bank.paths
            if Path(path).parent.name == self.object_name
        ]
        self.cross_domain = self._admit_cross_domain(self.bank.paths)
        before_qc = len(self.bank.paths)
        self.bank.paths = [
            path for path in self.bank.paths if self._memory_is_usable(path)
        ]
        self.memory_qc_rejected = before_qc - len(self.bank.paths)
        if not self.bank.paths:
            raise FileNotFoundError(
                f"No {self.object_name!r} memories under {self.bank.base}"
            )
        if self.cross_domain is None:
            self.sam3_phrase = self._recorded_phrase() or self.sam3_phrase
        self.index = LocalizeIndex(
            self.bank,
            weights=dict(RETRIEVAL_WEIGHTS),
            endpoint_distance=self.endpoint_distance_m,
            margin=RETRIEVAL_MARGIN,
        )
        self.mask: np.ndarray | None = None
        self.object_ground_xy: np.ndarray | None = None
        self.table_z: float | None = None
        self.target: dict[str, Any] | None = None
        self.target_xyz: np.ndarray | None = None
        self.target_q: np.ndarray | None = None
        self.gripper_released_to_oft = False
        self.initialized = False
        self.stage = "localize"
        self.near_contact = False
        self.query_count = 0

    # What a decision changes, besides the actions it returns.
    _DECISION_STATE = ("query_count", "stage", "near_contact", "gripper_released_to_oft")

    def decision_state(self) -> dict[str, Any]:
        """What ``restore`` needs to take back the decisions from here on."""
        return {name: getattr(self, name) for name in self._DECISION_STATE}

    def restore(self, state: dict[str, Any]) -> None:
        """Take back every decision since ``decision_state`` returned this."""
        vars(self).update(state)

    # Keys of an evaluation config's ``raag`` section passed through as constructor arguments.
    _CONFIG_KEYS = (
        "endpoint_distance_m",
        "reached_error_m",
        "reached_z_error_m",
        "reached_orientation_deg",
        "min_improvement_m",
        "localize_horizon",
        "interaction_open_loop",
        "interaction_close_intent_min_drop_deg",
        "gripper_release_distance_m",
        "distant_gripper_open_min_deg",
        "sam3_timeout_s",
        "near_xy_m",
        "orientation_weight",
        "delta_guidance",
        "localization",
        "blend_weight",
        "servo_max_step_m",
        "allow_cross_domain_bank",
    )

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        object_name: str,
        sam3_server_url: str,
    ) -> SO101RaagLocalizeController:
        """The controller an evaluation config describes; absent keys keep their defaults."""
        raag = config.get("raag") or {}
        close_sync = config["evaluation"].get("gripper_close_sync") or {}
        return cls(
            object_name,
            sam3_server_url,
            memory_tag=str(raag.get("memory_tag", "v1")),
            memory_split=str(raag.get("memory_split", "train")),
            direct_open_loop=int(config["evaluation"]["open_loop_steps"]),
            interaction_close_command_max_deg=float(
                close_sync.get("close_command_max_deg", 20.0)
            ),
            sam3_phrase=(raag.get("sam3_phrases") or {}).get(object_name),
            **{key: raag[key] for key in cls._CONFIG_KEYS if raag.get(key) is not None},
        )

    def _admit_cross_domain(self, memory_paths: list[str]) -> dict[str, Any] | None:
        """Refuse converted (``metadata.cross_domain``) memories unless the run admits them.

        Returns a summary for the run log, or None for a native bank.
        """
        foreign: dict[tuple[str, str], int] = {}
        for path in memory_paths:
            try:
                with np.load(path, allow_pickle=False) as data:
                    metadata = memory_metadata(data)
            except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
                continue  # unreadable: _memory_is_usable rejects it
            cross_domain = metadata.get("cross_domain")
            if cross_domain is None:
                continue
            target_robot = (
                cross_domain.get("target_robot") if isinstance(cross_domain, dict) else None
            )
            if target_robot != SO101.name:
                raise RuntimeError(
                    f"{path} was converted for robot {target_robot!r}, not {SO101.name!r}; "
                    "reconvert it with real_robot.perception.convert_sim_bank"
                )
            key = (
                str(cross_domain.get("source_bank")),
                str(cross_domain.get("source_robot")),
            )
            foreign[key] = foreign.get(key, 0) + 1
        if not foreign:
            return None
        count = sum(foreign.values())
        sources = ", ".join(f"{bank} ({robot}): {n}" for (bank, robot), n in foreign.items())
        if not self.allow_cross_domain_bank:
            raise RuntimeError(
                f"{count} of the {len(memory_paths)} {self.object_name!r} memories under "
                f"{self.bank.base} were converted from another domain ({sources}). Such a "
                "bank breaks the same-estimator rule by design, so it is only used when the "
                "run opts in: pass --allow-cross-domain-bank "
                "(raag.allow_cross_domain_bank: true)."
            )
        summary = {
            "memories": count,
            "of": len(memory_paths),
            "sources": [
                {"source_bank": bank, "source_robot": robot, "memories": n}
                for (bank, robot), n in foreign.items()
            ],
        }
        print(f"[RAAG] cross-domain memory bank admitted: {sources}", flush=True)
        return summary

    def _memory_is_usable(self, path: str) -> bool:
        """The bank builder's tracking QC (native memories only) plus a valid endpoint."""
        try:
            with np.load(path, allow_pickle=False) as data:
                metadata = memory_metadata(data)
                cross_domain = metadata.get("cross_domain") is not None
                if cross_domain and not self.allow_cross_domain_bank:
                    return False
                if not cross_domain:
                    tracking = metadata.get("tracking") or {}
                    d_close = float(tracking.get("d_close_mm", np.inf))
                    follow = float(tracking.get("follow_err_mm", np.inf))
                    travel = float(tracking.get("hand_travel_mm", 0.0))
                    wobble = float(tracking.get("pre_wobble_mm", np.inf))
                    if d_close > 60.0 or wobble > 150.0:
                        return False
                    if travel > 1.0 and follow / travel > 1.0:
                        return False
                eef = np.asarray(data["eef_pose"], dtype=np.float64)
                ground = np.asarray(data["obj_ground_xy"], dtype=np.float64)
                visible = np.asarray(data["obj_vis"], dtype=bool)
                close_f = min(int(data["close_f"]), len(eef) - 1)
                endpoint = grasp_endpoint(
                    gripper_grasp_dist(eef, close_f)[:close_f],
                    close_f,
                    self.endpoint_distance_m,
                )
                return bool(
                    visible[endpoint]
                    and np.all(np.isfinite(ground[endpoint]))
                    and dxy_world(ground[endpoint], eef[endpoint])
                    < self.endpoint_distance_m
                )
        except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
            return False

    def _recorded_phrase(self) -> str | None:
        """The SAM 3 phrase that the object's native memories were built with."""
        phrases = set()
        for path in self.bank.paths:
            with np.load(path, allow_pickle=False) as data:
                phrases.add((memory_metadata(data).get("track_phrases") or {}).get("obj"))
        if len(phrases) > 1:
            raise RuntimeError(
                f"The {self.object_name!r} memories under {self.bank.base} were built with different SAM 3 phrases: "
                f"{sorted(map(str, phrases))}"
            )
        return phrases.pop()

    def _live_phrase(self) -> str:
        """The phrase SAM 3 is asked on the first frame."""
        return self.sam3_phrase

    def _check_compatibility(self, sample: int, service_fingerprint: dict) -> list[str]:
        """Raise on any memory/live estimator mismatch; an admitted converted memory returns them."""
        metadata = memory_metadata(self.bank.load(sample))
        expected = estimator_identity(
            (self.annotator.camera.height, self.annotator.camera.width)
        )
        mismatches = [
            f"{key}: bank {metadata.get(key)!r} vs live {value!r}"
            for key, value in expected.items()
            if metadata.get(key) != value
        ]
        if metadata.get("calibration") != self.annotator.fingerprint():
            mismatches.append("calibration fingerprint differs")
        bank_segmenter = portable_segmenter_fingerprint(metadata.get("segmenter"))
        live_segmenter = portable_segmenter_fingerprint(service_fingerprint)
        if bank_segmenter != live_segmenter:
            mismatches.append("SAM3 fingerprint differs")
        # The SAM 3 phrase is part of the estimator.
        bank_phrase = (metadata.get("track_phrases") or {}).get("obj")
        if bank_phrase != self._live_phrase():
            mismatches.append(
                f"SAM3 phrase: bank {bank_phrase!r} vs live {self._live_phrase()!r}"
            )
        if not mismatches:
            return []
        if metadata.get("cross_domain") is not None and getattr(
            self, "allow_cross_domain_bank", False
        ):
            print(
                "[RAAG] cross-domain memory used despite (admitted by the run):\n- "
                + "\n- ".join(mismatches),
                flush=True,
            )
            return mismatches
        raise RuntimeError(
            "RAAG memory/live geometry is incompatible:\n- " + "\n- ".join(mismatches)
        )

    def _memory_provenance(self, sample: int) -> dict[str, Any] | None:
        """Where a converted memory came from (None for a native one), for the run log."""
        try:
            with np.load(self.bank.paths[sample], allow_pickle=False) as data:
                metadata = memory_metadata(data)
        except (IndexError, KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
            return None
        cross_domain = metadata.get("cross_domain")
        if not isinstance(cross_domain, dict):
            return None
        remap = cross_domain.get("tool_remap") or {}
        return {
            "source_bank": cross_domain.get("source_bank"),
            "source_sample": cross_domain.get("source_sample"),
            "source_robot": cross_domain.get("source_robot"),
            "world_to_base": cross_domain.get("world_to_base"),
            "tool_remap": {
                key: remap.get(key) for key in ("widowx_down_axis", "wxyz", "agreement")
            },
        }

    def initialize(self, observation: dict[str, Any]) -> dict[str, Any]:
        """Segment the first frame, keep the best-retrieving instance and fix the recalled target."""
        if self.initialized:
            raise RuntimeError("RAAG controller was initialized twice")
        raw_top = np.asarray(observation["raw_top_image"], dtype=np.uint8)
        state = np.asarray(observation["state"], dtype=np.float64)
        response = request_first_frame_candidates(
            self.sam3_server_url,
            raw_top,
            self._live_phrase(),
            self.sam3_timeout_s,
        )
        if response.get("image_hw") != list(raw_top.shape[:2]):
            raise RuntimeError(
                f"SAM3 mask frame {response.get('image_hw')} != camera {list(raw_top.shape[:2])}"
            )
        ranked = []
        for candidate in response.get("candidates", []):
            mask = np.asarray(candidate["mask"], dtype=bool)
            relobs = self.annotator.annotate(
                state, mask, None, raw_top.shape[:2], rgb=raw_top
            )
            target = self.index.retrieve_target(relobs)
            if target is not None and np.isfinite(target["dist"]):
                ranked.append(
                    (
                        float(target["dist"]),
                        -float(candidate["score"]),
                        candidate,
                        relobs,
                        target,
                    )
                )
        if not ranked:
            raise RuntimeError(
                f"SAM3 found no geometrically usable {self.object_name!r} candidate in the first frame"
            )
        _, _, candidate, relobs, target = min(
            ranked, key=lambda item: (item[0], item[1])
        )
        self.compatibility_overrides = self._check_compatibility(
            int(target["sample"]), response.get("fingerprint") or {}
        )
        self.object_ground_xy = np.asarray(relobs.obj_ground_xy, dtype=np.float64)
        self.table_z = float(relobs.table_z)
        self.target = target
        target_q = np.asarray(target["q"], dtype=np.float64)
        current_theta_raw = getattr(relobs, "obj_table_theta", None)
        current_theta = (
            float(current_theta_raw) if current_theta_raw is not None else float("nan")
        )
        memory_theta = float(target.get("obj_theta", np.nan))
        current_elong = float(getattr(relobs, "obj_elong", 0.0) or 0.0)
        elong = min(current_elong, float(target.get("obj_elong", 0.0) or 0.0))
        if elong >= 0.35 and np.isfinite(current_theta) and np.isfinite(memory_theta):
            delta_theta = (
                current_theta - memory_theta + np.pi / 2.0
            ) % np.pi - np.pi / 2.0
            target_q = rotate_quat_world_z(target_q, delta_theta)
        self.target_q = target_q
        self.target_xyz = eef_xyz_from_dxyz(
            self.object_ground_xy,
            self.table_z,
            np.asarray(target["d_xyz"], dtype=np.float64),
            target_q,
        )
        self.initialized = True
        self.mask = np.asarray(candidate["mask"], dtype=bool)
        details = {
            "object": self.object_name,
            "phrase": self._live_phrase(),
            "sam3_score": float(candidate["score"]),
            "sam3_candidates": len(response.get("candidates", [])),
            "sam3_server_timing": response.get("server_timing") or {},
            "memory_samples_after_qc": len(self.bank),
            "memory_samples_rejected_by_qc": self.memory_qc_rejected,
            "object_ground_xy": self.object_ground_xy.tolist(),
            "table_z": self.table_z,
            "target_eef_xyz": self.target_xyz.tolist(),
            "target_eef_q_wxyz": self.target_q.tolist(),
            "memory_sample": int(target["sample"]),
            "memory_path": self.bank.paths[int(target["sample"])],
            "matched_frame": int(target["matched_frame"]),
            "endpoint_frame": int(target["endpoint_frame"]),
            "retrieval_distance": float(target["dist"]),
            "retrieval_confidence": 1.0 / (1.0 + float(target["dist"])),
            # Accepted estimator mismatches and provenance of an admitted converted memory.
            "compatibility_overrides": list(self.compatibility_overrides),
            "cross_domain_bank": self.cross_domain,
            "memory_cross_domain": self._memory_provenance(int(target["sample"])),
        }
        print(f"RAAG first-frame detection/retrieval: {details}", flush=True)
        return details

    def _localization_reached(
        self,
        xy_error_m: float,
        current_z_m: float,
        orientation_error_rad: float,
    ) -> bool:
        """Near the recalled pose in XY and orientation, at or below its height (one-sided in Z)."""
        assert self.target_xyz is not None
        return bool(
            self.near_contact
            and xy_error_m <= self.reached_error_m
            and current_z_m <= self.target_xyz[2] + self.reached_z_error_m
            and orientation_error_rad <= self.reached_orientation_rad
        )

    def _interaction_prefix_len(
        self, actions: np.ndarray, current_state: np.ndarray
    ) -> tuple[int, bool]:
        """The interaction prefix, extended through the first decisive close (else the deepest close)."""
        chunk = np.asarray(actions, dtype=np.float64)
        current = np.asarray(current_state, dtype=np.float64).reshape(6)
        base = min(self.interaction_open_loop, len(chunk))
        if current[SO101.grip_idx] < float(SO101.grip_closed_thr):
            return base, False
        close_index = self._first_decisive_close_index(chunk)
        if close_index is None:
            close_index = self._first_close_intent_index(chunk, current)
        if close_index is None:
            return base, False
        extended = min(close_index + 1, self.direct_open_loop, len(chunk))
        return max(base, extended), extended > base

    def _first_decisive_close_index(self, actions: np.ndarray) -> int | None:
        """The first horizon whose gripper target is a decisive close, or None."""
        chunk = np.asarray(actions, dtype=np.float64)
        close_command_max = float(self.interaction_close_command_max_deg)
        close = np.flatnonzero(
            chunk[:, SO101.grip_idx] <= close_command_max
        )
        return None if len(close) == 0 else int(close[0])

    def _first_close_intent_index(
        self, actions: np.ndarray, current_state: np.ndarray
    ) -> int | None:
        """The horizon of the deepest gripper target, if it closes by the minimum drop; else None."""
        chunk = np.asarray(actions, dtype=np.float64)
        current = np.asarray(current_state, dtype=np.float64).reshape(6)
        min_drop = float(self.interaction_close_intent_min_drop_deg)
        gripper = chunk[:, SO101.grip_idx]
        deepest = int(np.argmin(gripper))
        if current[SO101.grip_idx] - gripper[deepest] < min_drop:
            return None
        return deepest

    def _update_gripper_authority(self, precontact_error_m: float) -> bool:
        """Hand the gripper to OFT, for good, once the tool first comes within the release distance."""
        if float(precontact_error_m) <= float(self.gripper_release_distance_m):
            self.gripper_released_to_oft = True
        return bool(self.gripper_released_to_oft)

    def _gripper_logits_owned_by_oft(
        self,
        logits: np.ndarray,
        bin_values: np.ndarray,
        current_state: np.ndarray,
        joint_min: np.ndarray,
        joint_max: np.ndarray,
        max_delta: np.ndarray,
        *,
        suppress_distant_close: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fix the gripper to OFT's safe MAP path; while distant, closing targets are masked first."""
        source = np.array(logits, dtype=np.float64, copy=True)
        gripper_values = np.asarray(bin_values[SO101.grip_idx], dtype=np.float64)
        if suppress_distant_close:
            distant_open_min_deg = float(self.distant_gripper_open_min_deg)
            allowed = gripper_values >= distant_open_min_deg
            if not np.any(allowed):
                # No bin above the threshold: allow only the widest opening.
                allowed = gripper_values == np.max(gripper_values)
            source[:, SO101.grip_idx, ~allowed] = -1.0e9

        tokens = constrained_map_token_paths(
            source[:, SO101.grip_idx : SO101.grip_idx + 1, :],
            bin_values[SO101.grip_idx : SO101.grip_idx + 1, :],
            current_state[SO101.grip_idx : SO101.grip_idx + 1],
            joint_min[SO101.grip_idx : SO101.grip_idx + 1],
            joint_max[SO101.grip_idx : SO101.grip_idx + 1],
            max_delta[SO101.grip_idx : SO101.grip_idx + 1],
        )[:, 0]
        conditioned = np.array(logits, dtype=np.float64, copy=True)
        conditioned[:, SO101.grip_idx, :] = -1.0e9
        horizons = np.arange(len(conditioned))
        conditioned[horizons, SO101.grip_idx, tokens] = source[
            horizons, SO101.grip_idx, tokens
        ]
        return conditioned, tokens, gripper_values[tokens]

    def _precontact_costs(self, poses: np.ndarray) -> np.ndarray:
        """Distance of tool poses to the recalled pose, in metres.

        Far from the object: XY only. Near it: XY plus height above the target, plus the
        weighted orientation error.
        """
        assert self.target_xyz is not None and self.target_q is not None
        poses = np.asarray(poses, dtype=np.float64).reshape(-1, 7)
        xy = np.linalg.norm(poses[:, :2] - self.target_xyz[None, :2], axis=1)
        if not self.near_contact:
            return xy
        z_above = np.maximum(poses[:, 2] - self.target_xyz[2], 0.0)
        angle = np.asarray(
            [quat_angle(pose[3:7], self.target_q, gripper_sym=True) for pose in poses]
        )
        return np.hypot(xy, z_above) + self.orientation_weight * angle

    def _frame_similarity(self, current_pose: np.ndarray) -> tuple[float, int]:
        """s_frame and the matched memory frame, as ``raag.method.localize_guide.match_and_chunk``."""
        from raag.method.localize_guide import match_and_chunk

        relobs = SimpleNamespace(
            eef_pose=np.asarray(current_pose, dtype=np.float64), table_z=self.table_z
        )
        _, frame, similarity = match_and_chunk(
            self.index,
            1.0,
            0.0,
            1,
            int(self.target["sample"]),
            relobs,
            self.object_ground_xy,
            endpoint_distance=self.index.endpoint_distance,
        )
        return float(similarity), int(frame)

    def _blend_targets(
        self,
        policy_actions: np.ndarray,
        current_state: np.ndarray,
        weight: float,
        servo_step: np.ndarray,
        joint_min: np.ndarray,
        joint_max: np.ndarray,
        max_delta: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str | None]:
        """Move target h's tool to ``(1 - w) p_h + w (p_now + (h + 1) servo_step)`` by IK.

        Orientation and gripper stay the policy's. The chunk stops before the first target
        that is unreachable, leaves the joint envelope or jumps more than ``max_delta``.
        """
        assert self.kinematics is not None
        actions = np.asarray(policy_actions, dtype=np.float64).reshape(-1, 6)
        current = np.asarray(current_state, dtype=np.float64).reshape(6)
        start = np.asarray(self.kinematics.forward(current), dtype=np.float64)[:3, 3]
        targets, goals, residuals = [], [], []
        previous = current
        stop_reason = None
        for h, action in enumerate(actions):
            tool = np.asarray(self.kinematics.forward(action), dtype=np.float64)
            goal = tool.copy()
            goal[:3, 3] = (1.0 - weight) * tool[:3, 3] + weight * (
                start + (h + 1) * servo_step
            )
            target = action.copy()
            if weight > 0.0:
                try:
                    arm = self.kinematics.inverse(
                        action,
                        goal,
                        rotation_tolerance_deg=180.0,
                        joint_limits_deg=(joint_min, joint_max),
                    )
                except ValueError as exc:
                    stop_reason = f"unreachable at step {h}: {exc}"
                    break
                target[: len(arm)] = np.asarray(arm, dtype=np.float64)
            if np.any(target < joint_min) or np.any(target > joint_max):
                stop_reason = f"leaves the joint envelope at step {h}"
                break
            if np.any(np.abs(target - previous) > max_delta):
                stop_reason = f"joint jump above max_delta at step {h}"
                break
            reached = np.asarray(self.kinematics.forward(target), dtype=np.float64)
            residuals.append(float(np.linalg.norm(reached[:3, 3] - goal[:3, 3])))
            targets.append(target)
            goals.append(goal[:3, 3])
            previous = target
        return (
            np.asarray(targets, dtype=np.float64).reshape(-1, 6),
            np.asarray(goals, dtype=np.float64).reshape(-1, 3),
            np.asarray(residuals, dtype=np.float64),
            stop_reason,
        )

    def _select_linear_blend(
        self,
        guided_logits: np.ndarray,
        bin_values: np.ndarray,
        current_state: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray, np.ndarray],
        current_pose: np.ndarray,
        current_selection_cost: float,
        shared: dict[str, Any],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Blend operator: the policy decode blended with a servo step toward the recalled pose.

        The blended prefix closest to the recalled pose runs; without an improvement over the
        current pose, the policy's own safe path runs.
        """
        assert self.target is not None and self.target_xyz is not None
        joint_min, joint_max, max_delta = bounds
        decoded = map_delta_trajectory(guided_logits, bin_values, current_state, *bounds)
        s_init = 1.0 / (1.0 + float(self.target["dist"]))
        s_frame, matched_frame = self._frame_similarity(current_pose)
        weight = (
            float(np.clip(s_init * s_frame, 0.0, 1.0))
            if self.blend_weight is None
            else float(self.blend_weight)
        )
        servo = np.asarray(self.target_xyz, dtype=np.float64) - current_pose[:3]
        servo_distance = float(np.linalg.norm(servo))
        if servo_distance > self.servo_max_step_m:
            servo = servo * (self.servo_max_step_m / servo_distance)
        targets, goals, residuals, stop_reason = self._blend_targets(
            decoded.absolute_actions,
            current_state,
            weight,
            servo,
            joint_min,
            joint_max,
            max_delta,
        )
        policy_costs = self._precontact_costs(
            np.asarray(
                [
                    eef_pose_for_joints(self.annotator, action)
                    for action in decoded.absolute_actions
                ]
            )
        )
        costs = (
            self._precontact_costs(
                np.asarray(
                    [eef_pose_for_joints(self.annotator, target) for target in targets]
                )
            )
            if len(targets)
            else np.zeros(0)
        )
        blend = {
            **shared,
            "localization_operator": "blend",
            "blend_weight": weight,
            "blend_weight_source": (
                "retrieval_confidence" if self.blend_weight is None else "fixed"
            ),
            "retrieval_similarity_init": s_init,
            "frame_similarity": s_frame,
            "memory_matched_frame": matched_frame,
            "servo_step_m": servo.tolist(),
            "servo_target_distance_m": servo_distance,
            "blend_stop_reason": stop_reason,
            "blended_targets_available": int(len(targets)),
            "ik_position_residual_mm": (residuals * 1000.0).tolist(),
            "blended_prefix_cost_m": costs.tolist(),
            "policy_prefix_cost_m": policy_costs.tolist(),
            "policy_token_indices": decoded.token_indices.tolist(),
            "raw_greedy_token_indices": _token_list(decoded.raw_greedy_token_indices),
            "constrained_token_count": decoded.constrained_token_count,
            "policy_log_probability": decoded.policy_log_probability,
            "current_selection_cost_m": current_selection_cost,
        }
        best = -1
        if len(costs):
            scored_horizon = min(
                max(1, self.localize_horizon), max(1, self.direct_open_loop), len(costs)
            )
            best = int(np.argmin(costs[:scored_horizon]))
        if best < 0 or float(costs[best]) > current_selection_cost - self.min_improvement_m:
            selected = decoded.absolute_actions[: self.direct_open_loop]
            return selected, {
                **blend,
                "mode": "raag_fallback_safe_top1",
                "guidance_applied": False,
                "fallback_reason": (
                    "no_blended_prefix_meets_min_improvement"
                    if best >= 0
                    else f"no_blended_target ({stop_reason})"
                ),
                "selected_prefix_len": len(selected),
                "delta_actions_deg": decoded.delta_actions[: len(selected)].tolist(),
                "token_indices": decoded.token_indices[: len(selected)].tolist(),
                "best_blended_error_m": None if best < 0 else float(costs[best]),
                "required_improvement_m": self.min_improvement_m,
            }
        count = min(best + 1, self.direct_open_loop)
        selected = targets[:count]
        delta = selected.copy()
        delta[:, :-1] -= current_state[None, :-1]
        return selected, {
            **blend,
            "mode": "raag_linear_blend",
            "guidance_applied": True,
            "selected_prefix_len": int(count),
            "best_prefix_index": best,
            "guided_horizon_to_best": best + 1,
            "delta_actions_deg": delta.tolist(),
            "blended_goal_xyz": goals[:count].tolist(),
            "best_blended_error_m": float(costs[best]),
            "actual_blended_improvement_m": float(
                current_selection_cost - costs[best]
            ),
        }

    def _select_guided(
        self,
        guided_logits: np.ndarray,
        bin_values: np.ndarray,
        current_state: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray, np.ndarray],
        current_selection_cost: float,
        shared: dict[str, Any],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Guidance operator: particle posterior over the tokens, tilted toward the recalled pose.

        The guided prefix up to its best pose runs; without an improvement over the current
        pose, the policy's highest-probability safe path runs.
        """
        energy_scale_m = float(self.delta_guidance.get("energy_scale_m", 0.05))
        if energy_scale_m <= 0.0:
            raise ValueError("raag.delta_guidance.energy_scale_m must be positive")

        def energy_fn(joints_batch: np.ndarray) -> np.ndarray:
            poses = eef_poses_for_joints(self.annotator, joints_batch)
            return self._precontact_costs(poses) / energy_scale_m

        guided = guide_delta_trajectory(
            guided_logits,
            bin_values,
            current_state,
            *bounds,
            energy_fn,
            DeltaGuidanceConfig(
                particles=int(self.delta_guidance.get("particles", 32)),
                branches_per_particle=int(
                    self.delta_guidance.get("branches_per_particle", 4)
                ),
                beta=float(self.delta_guidance.get("beta", 2.0)),
                temperature=float(self.delta_guidance.get("temperature", 1.0)),
                top_k=int(self.delta_guidance.get("top_k", 32)),
                seed=int(self.delta_guidance.get("seed", 404)) + self.query_count,
            ),
        )
        metric_errors = guided.energies * energy_scale_m
        scored_horizon = min(
            max(1, self.localize_horizon),
            max(1, self.direct_open_loop),
            len(metric_errors),
        )
        best = int(np.argmin(metric_errors[:scored_horizon]))
        improvement = float(current_selection_cost - metric_errors[best])
        if float(metric_errors[best]) > current_selection_cost - self.min_improvement_m:
            top1 = map_delta_trajectory(guided_logits, bin_values, current_state, *bounds)
            selected = top1.absolute_actions[: self.direct_open_loop]
            return selected, {
                **shared,
                "mode": "raag_fallback_safe_top1",
                "guidance_applied": False,
                "fallback_reason": "no_guided_prefix_meets_min_improvement",
                "selected_prefix_len": len(selected),
                "delta_actions_deg": top1.delta_actions[: len(selected)].tolist(),
                "token_indices": top1.token_indices[: len(selected)].tolist(),
                "raw_greedy_token_indices": _token_list(
                    top1.raw_greedy_token_indices, len(selected)
                ),
                "constrained_token_count": top1.constrained_token_count,
                "policy_log_probability": top1.policy_log_probability,
                "best_guided_error_m": float(metric_errors[best]),
                "required_improvement_m": self.min_improvement_m,
                "actual_guided_improvement_m": improvement,
                "raag_candidate_constrained_token_count": guided.constrained_token_count,
            }
        count = min(best + 1, self.direct_open_loop)
        selected = guided.absolute_actions[:count]
        return selected, {
            **shared,
            "mode": "raag_delta_serial_probability_guidance",
            "guidance_applied": True,
            "selected_prefix_len": count,
            "guided_horizon_to_best": best + 1,
            "best_prefix_index": best,
            "delta_actions_deg": guided.delta_actions[:count].tolist(),
            "token_indices": guided.token_indices[:count].tolist(),
            "raw_greedy_token_indices": _token_list(guided.raw_greedy_token_indices, count),
            "constrained_token_count": guided.constrained_token_count,
            "guided_energy": guided.energies.tolist(),
            "policy_log_probability": guided.policy_log_probability,
            "posterior_score": guided.posterior_score,
            "retained_particles": guided.retained_particles,
            "best_guided_error_m": float(metric_errors[best]),
            "actual_guided_improvement_m": improvement,
        }

    def _select_direct(
        self,
        logits: np.ndarray,
        bin_values: np.ndarray,
        current_state: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray, np.ndarray],
        common: dict[str, Any],
        reached_by: str | None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """After the hand-off: the policy's own safe path, through its first close if one is due."""
        decoded = map_delta_trajectory(logits, bin_values, current_state, *bounds)
        decisive_close = self._first_decisive_close_index(decoded.absolute_actions)
        close_step = (
            decisive_close
            if decisive_close is not None
            else self._first_close_intent_index(decoded.absolute_actions, current_state)
        )
        count, close_extended = self._interaction_prefix_len(
            decoded.absolute_actions, current_state
        )
        selected = decoded.absolute_actions[:count]
        return selected, {
            **common,
            "mode": "direct_vla_delta_greedy",
            "guidance_applied": False,
            "selected_prefix_len": len(selected),
            "interaction_close_extended": close_extended,
            "vla_close_ready": close_step is not None,
            "vla_close_step": close_step,
            "vla_decisive_close_step": decisive_close,
            "gripper_control_owner": "oft",
            "distant_gripper_close_suppressed": False,
            "delta_actions_deg": decoded.delta_actions[: len(selected)].tolist(),
            "policy_log_probability": decoded.policy_log_probability,
            "raw_greedy_token_indices": _token_list(decoded.raw_greedy_token_indices),
            "constrained_token_count": decoded.constrained_token_count,
            "localization_reached_by": reached_by,
        }

    def select_delta_logits(
        self,
        payload: dict[str, Any],
        current_state: np.ndarray,
        safety: dict[str, Any],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Choose the executed prefix of one parallel OFT logits tensor, with its diagnostic."""
        if not self.initialized or self.target is None:
            raise RuntimeError("initialize RAAG before decoding delta logits")
        assert self.object_ground_xy is not None and self.table_z is not None
        assert self.target_xyz is not None and self.target_q is not None
        self.query_count += 1
        logits = np.asarray(payload["action_bin_logits"], dtype=np.float64)
        bin_values = np.asarray(payload["action_bin_values"], dtype=np.float64)
        if logits.ndim != 3 or logits.shape[:2] != (10, 6):
            raise ValueError(
                f"discrete OFT logits must be (10,6,B), got {logits.shape}"
            )
        if bin_values.shape != (6, logits.shape[-1]):
            raise ValueError(
                f"discrete OFT bin values must be (6,{logits.shape[-1]}), "
                f"got {bin_values.shape}"
            )

        current_state = np.asarray(current_state, dtype=np.float64).reshape(6)
        bounds = (
            np.asarray(safety["action_min_deg"], dtype=np.float64),
            np.asarray(safety["action_max_deg"], dtype=np.float64),
            np.asarray(safety["max_delta_deg"], dtype=np.float64),
        )
        current_relation = relation_for_joints(
            self.annotator, current_state, self.object_ground_xy, self.table_z
        )
        target_relation = np.asarray(self.target["d_xyz"], dtype=np.float64)
        current_pose = eef_pose_for_joints(self.annotator, current_state)
        current_xy_error_m = float(
            np.linalg.norm(current_pose[:2] - self.target_xyz[:2])
        )
        current_orientation_error_rad = quat_angle(
            current_pose[3:7], self.target_q, gripper_sym=True
        )
        current_precontact_position_error_m = float(
            np.hypot(
                current_xy_error_m,
                max(float(current_pose[2] - self.target_xyz[2]), 0.0),
            )
        )
        current_pose_cost = (
            current_precontact_position_error_m
            + self.orientation_weight * current_orientation_error_rad
        )
        gripper_guard_active = not self._update_gripper_authority(
            current_precontact_position_error_m
        )
        if current_xy_error_m <= self.near_xy_m:
            self.near_contact = True
        geometry_reached = self._localization_reached(
            current_xy_error_m,
            float(current_pose[2]),
            current_orientation_error_rad,
        )
        # Hand off at the pre-contact pose once the gripper belongs to OFT.
        reached_by = (
            "precontact_crossing"
            if self.stage == "localize"
            and geometry_reached
            and self.gripper_released_to_oft
            else None
        )
        if reached_by is not None:
            self.stage = "direct_after_localize"

        common = {
            "stage": self.stage,
            "action_semantics": ACTION_SEMANTICS,
            "delta_reference": DELTA_REFERENCE,
            "localization_geometry_reached": geometry_reached,
            "gripper_release_latched": bool(self.gripper_released_to_oft),
            "gripper_release_distance_m": float(self.gripper_release_distance_m),
            "current_relation_error_m": float(
                np.linalg.norm(current_relation - target_relation)
            ),
            "current_target_xyz_error_m": float(
                np.linalg.norm(current_pose[:3] - self.target_xyz)
            ),
            "current_target_xy_error_m": current_xy_error_m,
            "current_target_z_error_m": float(abs(current_pose[2] - self.target_xyz[2])),
            "current_target_orientation_error_deg": float(
                np.rad2deg(current_orientation_error_rad)
            ),
        }
        if self.stage != "localize":
            return self._select_direct(
                logits, bin_values, current_state, bounds, common, reached_by
            )

        guided_logits, oft_gripper_tokens, oft_gripper_targets = (
            self._gripper_logits_owned_by_oft(
                logits,
                bin_values,
                current_state,
                *bounds,
                suppress_distant_close=gripper_guard_active,
            )
        )
        shared = {
            **common,
            "selection_metric": "target_pose" if self.near_contact else "target_xy",
            "near_contact_latched": self.near_contact,
            "gripper_control_owner": (
                "raag_distant_close_guard" if gripper_guard_active else "oft"
            ),
            "distant_gripper_close_suppressed": gripper_guard_active,
            "vla_close_ready": False,
            "vla_close_step": None,
            "vla_decisive_close_step": None,
            "memory_sample": int(self.target["sample"]),
            "oft_gripper_token_indices": oft_gripper_tokens.tolist(),
            "oft_gripper_targets_deg": oft_gripper_targets.tolist(),
            "memory_action_executed": False,
        }
        current_selection_cost = (
            current_pose_cost if self.near_contact else current_xy_error_m
        )
        if self.localization == "blend":
            return self._select_linear_blend(
                guided_logits,
                bin_values,
                current_state,
                bounds,
                current_pose,
                current_selection_cost,
                shared,
            )
        return self._select_guided(
            guided_logits,
            bin_values,
            current_state,
            bounds,
            current_selection_cost,
            shared,
        )
