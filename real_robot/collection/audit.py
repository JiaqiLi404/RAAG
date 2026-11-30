from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..calibration.profile import validate_profile
from .config import (
    DEFAULT_COLLECTION_CONFIG,
    JOINT_FEATURE_NAMES,
    expand_episode_metadata,
    expected_camera_features,
    load_collection_config,
    resolve_collection_config,
)
from .images import image_to_uint8_hwc
from .session import REPO_ROOT, build_recorded_collection_contract, collection_contract_errors


def _to_numpy(value: object) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _episode_indices(dataset: Any) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = {}
    for row_index, episode_index in enumerate(dataset.hf_dataset["episode_index"]):
        if hasattr(episode_index, "item"):
            episode_index = episode_index.item()
        groups.setdefault(int(episode_index), []).append(row_index)
    return groups


def _feature_names(dataset: Any, key: str) -> list[str]:
    return list(dataset.features.get(key, {}).get("names", []))


def _image_metrics(value: object) -> dict[str, float | list[int]]:
    image = image_to_uint8_hwc(value, size=256)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return {
        "shape": list(_to_numpy(value).shape),
        "mean_intensity": float(np.mean(gray)),
        "dark_fraction": float(np.mean(gray < 8)),
        "bright_fraction": float(np.mean(gray > 247)),
        "laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def audit_dataset(
    dataset: Any,
    manifest: dict[str, Any],
    require_complete: bool,
    provenance_errors: list[str] | None = None,
) -> dict[str, Any]:
    errors: list[str] = list(provenance_errors or [])
    warnings: list[str] = []
    planned = expand_episode_metadata(manifest)
    groups = _episode_indices(dataset)
    actual_ids = set(groups)
    planned_ids = set(planned)
    planned_training_ids = {
        episode_id
        for episode_id, metadata in planned.items()
        if metadata["purpose"] == "training_demo"
    }
    undeclared = sorted(actual_ids - planned_ids)
    missing = sorted(planned_ids - actual_ids)
    if undeclared:
        errors.append(f"dataset contains undeclared episodes: {undeclared}")
    if missing and require_complete:
        errors.append(f"dataset is missing planned episodes: {missing}")
    elif missing:
        warnings.append(
            f"collection plan is incomplete: {len(missing)} planned episodes not recorded yet"
        )

    expected_fps = int(manifest["recording"]["fps"])
    if int(dataset.fps) != expected_fps:
        errors.append(f"dataset fps {dataset.fps} != manifest fps {expected_fps}")
    for key in ("observation.state", "action"):
        if key not in dataset.features:
            errors.append(f"missing feature: {key}")
        elif _feature_names(dataset, key) != JOINT_FEATURE_NAMES:
            errors.append(f"{key} names/order differ from canonical SO101 order")
    camera_shapes = expected_camera_features(manifest)
    for key, expected_shape in camera_shapes.items():
        feature = dataset.features.get(key)
        if feature is None:
            errors.append(f"missing camera feature: {key}")
        elif tuple(feature.get("shape", ())) != expected_shape:
            errors.append(f"{key} metadata shape {feature.get('shape')} != {expected_shape}")

    profile_path = Path(str(manifest["dataset"]["calibration_profile"]))
    if not profile_path.is_absolute():
        profile_path = REPO_ROOT / profile_path
    profile_report: dict[str, Any] | None = None
    if profile_path.is_dir():
        profile_report = validate_profile(profile_path)
        if profile_report["status"] != "accepted":
            warnings.append(
                f"calibration profile is {profile_report['status']}; raw image training data "
                "remain usable, but metric geometry consumers are not ready"
            )
    else:
        warnings.append(f"calibration profile not found locally: {profile_path}")

    episode_reports: list[dict[str, Any]] = []
    task_counts: Counter[str] = Counter()
    for episode_index in sorted(actual_ids & planned_ids):
        meta = planned[episode_index]
        indices = groups[episode_index]
        task_counts[str(meta["task_id"])] += 1
        states = np.asarray(
            [_to_numpy(dataset.hf_dataset[index]["observation.state"]) for index in indices],
            dtype=np.float64,
        )
        actions = np.asarray(
            [_to_numpy(dataset.hf_dataset[index]["action"]) for index in indices],
            dtype=np.float64,
        )
        timestamps = np.asarray(
            [float(dataset.hf_dataset[index]["timestamp"]) for index in indices], dtype=np.float64
        )
        ep_errors: list[str] = []
        ep_warnings: list[str] = []
        if states.shape != (len(indices), 6) or actions.shape != (len(indices), 6):
            ep_errors.append(f"invalid state/action shapes: {states.shape}, {actions.shape}")
        if not np.all(np.isfinite(states)) or not np.all(np.isfinite(actions)):
            ep_errors.append("state/action contains non-finite values")
        minimum_frames = expected_fps * 3
        if len(indices) < minimum_frames:
            ep_errors.append(f"only {len(indices)} frames; require at least {minimum_frames}")

        # Check the task index of every frame; decode video (``dataset[index]``) only at both ends.
        task_indices = {
            int(_to_numpy(dataset.hf_dataset[index]["task_index"]).reshape(-1)[0])
            for index in indices
            if "task_index" in dataset.hf_dataset[index]
        }
        if len(task_indices) > 1:
            ep_errors.append(f"multiple task indices within episode: {sorted(task_indices)}")
        instruction_sample_indices = sorted({indices[0], indices[-1]})
        instructions = {
            str(dataset[index].get("task", "")) for index in instruction_sample_indices
        }
        instruction = str(meta["instruction"])
        if instructions != {instruction}:
            ep_errors.append(
                f"instruction mismatch within episode: dataset={sorted(instructions)!r}, "
                f"manifest={instruction!r}"
            )

        dt = np.diff(timestamps)
        median_fps = float(1.0 / np.median(dt)) if len(dt) and np.median(dt) > 0 else float("nan")
        if not math.isfinite(median_fps) or abs(median_fps - expected_fps) > expected_fps * 0.15:
            ep_warnings.append(f"measured timestamp rate is {median_fps:.2f} Hz")

        tracking_p95 = float("nan")
        action_jump_p99 = float("nan")
        if len(actions) >= 2 and actions.shape[1] == 6 and states.shape[1] == 6:
            tracking = np.abs(actions[:-1, :5] - states[1:, :5])
            tracking_p95 = float(np.percentile(tracking, 95))
            action_jump_p99 = float(np.percentile(np.abs(np.diff(actions[:, :5], axis=0)), 99))
            if tracking_p95 > 12.0:
                ep_warnings.append(
                    f"joint command-to-next-state p95 error is {tracking_p95:.1f} deg"
                )
            if action_jump_p99 > 15.0:
                ep_warnings.append(f"joint command p99 jump is {action_jump_p99:.1f} deg/frame")

        gripper = actions[:, 5] if actions.ndim == 2 and actions.shape[1] == 6 else np.asarray([])
        gripper_span = float(np.ptp(gripper)) if len(gripper) else 0.0
        gripper_excursion_onsets = 0
        reopened = False
        if len(gripper):
            farthest = int(np.argmax(np.abs(gripper - gripper[0])))
            direction = float(np.sign(gripper[farthest] - gripper[0]))
            progress = direction * (gripper - gripper[0])
            active = progress > max(10.0, 0.4 * gripper_span)
            gripper_excursion_onsets = int(
                np.count_nonzero(np.diff(active.astype(np.int8), prepend=0) == 1)
            )
            tail = gripper[-min(expected_fps, len(gripper)) :]
            reopened = bool(np.median(np.abs(tail - gripper[0])) <= max(12.0, 0.3 * gripper_span))
        if gripper_span < 20.0:
            ep_errors.append(
                f"gripper excursion is only {gripper_span:.1f}; no clear grasp/release"
            )
        # Advisory gripper heuristics for manual review; they never reject supervised data.
        if gripper_excursion_onsets != 1:
            ep_warnings.append(
                f"detected {gripper_excursion_onsets} large gripper excursions; "
                "review visually if this episode is later promoted to RAAG memory"
            )
        if not reopened:
            ep_warnings.append(
                "final gripper pose differs from the initial pose; review visually if "
                "this episode is later promoted to RAAG memory"
            )

        sampled_image_metrics: dict[str, list[dict[str, Any]]] = {"top": [], "wrist": []}
        cross_view_differences: list[float] = []
        sample_offsets = sorted({0, len(indices) // 2, len(indices) - 1})
        for offset in sample_offsets:
            frame = dataset[indices[offset]]
            decoded: dict[str, np.ndarray] = {}
            for camera in ("top", "wrist"):
                key = f"observation.images.{camera}"
                if key not in frame:
                    ep_errors.append(f"decoded frame is missing {key}")
                    continue
                raw_shape = tuple(_to_numpy(frame[key]).shape)
                expected = camera_shapes[key]
                # Readers may return HWC or CHW; preserve the exact resolution.
                if raw_shape not in (expected, (expected[2], expected[0], expected[1])):
                    ep_errors.append(f"{camera} decoded shape {raw_shape} != {expected}")
                metrics = _image_metrics(frame[key])
                sampled_image_metrics[camera].append(metrics)
                decoded[camera] = image_to_uint8_hwc(frame[key], size=256)
                if metrics["dark_fraction"] > 0.75 or metrics["bright_fraction"] > 0.75:
                    ep_warnings.append(f"{camera} sample at frame {offset} is mostly clipped")
                if metrics["laplacian_variance"] < 15.0:
                    ep_warnings.append(f"{camera} sample at frame {offset} may be blurred")
            if set(decoded) == {"top", "wrist"}:
                difference = float(
                    np.mean(
                        np.abs(
                            decoded["top"].astype(np.float32)
                            - decoded["wrist"].astype(np.float32)
                        )
                    )
                )
                cross_view_differences.append(difference)
        if cross_view_differences and max(cross_view_differences) < 2.0:
            ep_errors.append("top and wrist samples are nearly identical; check camera indices")

        episode_reports.append(
            {
                "episode_index": episode_index,
                "task_id": meta["task_id"],
                "scene_cell": meta["scene_cell"],
                "frames": len(indices),
                "duration_s": float(len(indices) / expected_fps),
                "timestamp_rate_hz": median_fps,
                "tracking_error_p95_deg": tracking_p95,
                "action_jump_p99_deg_per_frame": action_jump_p99,
                "gripper_excursion": gripper_span,
                "gripper_excursion_onsets": gripper_excursion_onsets,
                "reopened": reopened,
                "image_samples": sampled_image_metrics,
                "cross_view_mean_abs_difference": cross_view_differences,
                "errors": ep_errors,
                "warnings": ep_warnings,
            }
        )
        errors.extend(f"episode {episode_index}: {message}" for message in ep_errors)
        warnings.extend(f"episode {episode_index}: {message}" for message in ep_warnings)

    metric_geometry_ready = bool(
        profile_report and profile_report["status"] == "accepted"
    )
    data_valid = not errors
    training_ready = data_valid and planned_training_ids.issubset(actual_ids)
    raag_preprocessing_ready = data_valid and metric_geometry_ready
    status = "fail" if errors else ("warning" if warnings else "pass")
    return {
        "schema_version": 1,
        "status": status,
        "dataset_repo_id": manifest["dataset"]["repo_id"],
        "episodes_recorded": len(actual_ids),
        "episodes_planned": len(planned_ids),
        "task_counts": dict(sorted(task_counts.items())),
        "recorded_data_valid": data_valid,
        "training_ready": training_ready,
        "raag_preprocessing_ready": raag_preprocessing_ready,
        "metric_geometry_ready": metric_geometry_ready,
        "calibration_status": profile_report["status"] if profile_report else "unavailable",
        "errors": errors,
        "warnings": warnings,
        "episodes": episode_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a LeRobot SO101 collection.")
    parser.add_argument(
        "--config",
        default=DEFAULT_COLLECTION_CONFIG,
        help="Config short name or YAML path.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    try:
        from lerobot.datasets import LeRobotDataset
    except ImportError as exc:
        raise RuntimeError("Run the auditor in the conda 'lerobot' environment") from exc
    config_path = resolve_collection_config(args.config)
    manifest = load_collection_config(config_path)
    repo_id = str(manifest["dataset"]["repo_id"])
    root = Path(str(manifest["dataset"]["root"])).resolve()
    dataset = LeRobotDataset(
        repo_id,
        root=root,
        return_uint8=True,
        video_backend="pyav",
    )
    episodes = expand_episode_metadata(manifest)
    expected_contract = build_recorded_collection_contract(root, manifest, config_path, episodes)
    provenance_errors = collection_contract_errors(root, expected_contract)
    report = audit_dataset(
        dataset,
        manifest,
        args.require_complete,
        provenance_errors=provenance_errors,
    )
    destination = args.output or root / "audit.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {key: report[key] for key in report if key != "episodes"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved full audit: {destination.resolve()}")
    if report["status"] == "fail":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
