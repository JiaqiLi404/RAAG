from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..calibration.charuco import load_config, require_section
from ..calibration.handeye import HAND_EYE_METHODS, solve_eye_in_hand
from ..calibration.transforms import (
    average_transforms,
    invert_transform,
    rotation_angle_deg,
)
from ..kinematics import URDFKinematics


def closure_errors(
    base_tool: np.ndarray,
    camera_board: np.ndarray,
    tool_camera: np.ndarray,
    reference: np.ndarray,
    indices: np.ndarray,
) -> tuple[float, float]:
    translation_mm: list[float] = []
    rotation_deg: list[float] = []
    for index in indices:
        delta = invert_transform(reference) @ base_tool[index] @ tool_camera @ camera_board[index]
        translation_mm.append(float(np.linalg.norm(delta[:3, 3]) * 1000.0))
        rotation_deg.append(rotation_angle_deg(delta[:3, :3]))
    return (
        float(np.sqrt(np.mean(np.square(translation_mm)))),
        float(np.sqrt(np.mean(np.square(rotation_deg)))),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate LeRobot-degree to URDF geometric-zero corrections from eye-in-hand samples."
    )
    parser.add_argument("--samples", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--fit-joints",
        nargs="+",
        default=["shoulder_lift", "elbow_flex", "wrist_flex"],
        help="Only fit identifiable internal joints; base pan and terminal roll are gauge freedoms.",
    )
    parser.add_argument("--bound-deg", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=404)
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite URDF-zero result: {destination}. Use a new versioned path."
        )

    payload = np.load(args.samples)
    if "joint_positions_deg" not in payload:
        raise ValueError("Samples must contain joint_positions_deg; recapture with the current collector.")
    joints = np.asarray(payload["joint_positions_deg"], dtype=np.float64)
    camera_board = np.asarray(payload["T_camera_board"], dtype=np.float64)
    robot = require_section(load_config(args.config), "robot")
    names = list(robot.get("joint_names", []))
    if joints.shape != (len(camera_board), len(names)):
        raise ValueError("joint_positions_deg does not match the configured robot.joint_names")
    fit_indices = np.asarray([names.index(name) for name in args.fit_joints], dtype=int)
    kinematics = URDFKinematics(
        str(robot["urdf_path"]),
        str(robot.get("target_frame", "gripper_frame_link")),
        names,
    )
    all_indices = np.arange(len(joints))
    test_indices = all_indices[all_indices % 4 == 0]
    train_indices = all_indices[all_indices % 4 != 0]
    if len(train_indices) < 10 or len(test_indices) < 3:
        raise ValueError("Need at least 14 diverse samples for a meaningful train/held-out split.")

    def evaluate(offsets: np.ndarray):
        base_tool = np.asarray(
            [kinematics.forward_kinematics(sample + offsets) for sample in joints], dtype=np.float64
        )
        transforms, _ = solve_eye_in_hand(
            base_tool[train_indices], camera_board[train_indices], HAND_EYE_METHODS["PARK"]
        )
        tool_camera = transforms["T_tool_camera"]
        candidates = [base_tool[i] @ tool_camera @ camera_board[i] for i in train_indices]
        reference = average_transforms(candidates)
        train_error = closure_errors(base_tool, camera_board, tool_camera, reference, train_indices)
        test_error = closure_errors(base_tool, camera_board, tool_camera, reference, test_indices)
        # Train closure error (translation in units of the 5 mm acceptance limit) plus an L2 pull on the offsets.
        score = train_error[0] / 5.0 + train_error[1] + 0.03 * float(np.linalg.norm(offsets))
        return score, train_error, test_error

    rng = np.random.default_rng(args.seed)
    best = np.zeros(len(names), dtype=np.float64)
    best_score, train_error, test_error = evaluate(best)
    for scale, count in ((12.0, 1200), (5.0, 1000), (2.0, 800)):
        centre = best.copy()
        for _ in range(count):
            candidate = best.copy()
            candidate[fit_indices] = np.clip(
                centre[fit_indices] + rng.normal(0.0, scale, len(fit_indices)),
                -args.bound_deg,
                args.bound_deg,
            )
            score, train_candidate, test_candidate = evaluate(candidate)
            if score < best_score:
                best, best_score = candidate, score
                train_error, test_error = train_candidate, test_candidate
    for step in (1.0, 0.3, 0.1):
        improved = True
        while improved:
            improved = False
            for index in fit_indices:
                for direction in (-1.0, 1.0):
                    candidate = best.copy()
                    candidate[index] = np.clip(
                        candidate[index] + direction * step, -args.bound_deg, args.bound_deg
                    )
                    score, train_candidate, test_candidate = evaluate(candidate)
                    if score < best_score:
                        best, best_score = candidate, score
                        train_error, test_error = train_candidate, test_candidate
                        improved = True

    result = {
        "method": "eye-in-hand PARK with deterministic random/coordinate search",
        "joint_names": names,
        "fit_joints": args.fit_joints,
        "joint_zero_offsets_deg": best.tolist(),
        "samples": int(len(joints)),
        "train_samples": int(len(train_indices)),
        "held_out_samples": int(len(test_indices)),
        "train_translation_rmse_mm": train_error[0],
        "train_rotation_rmse_deg": train_error[1],
        "held_out_translation_rmse_mm": test_error[0],
        "held_out_rotation_rmse_deg": test_error[1],
        "note": "Does not modify LeRobot motor calibration; copy accepted offsets into robot.joint_zero_offsets_deg.",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
