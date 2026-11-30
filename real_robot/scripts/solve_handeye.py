from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..calibration.charuco import load_config, require_section
from ..calibration.handeye import (
    HAND_EYE_METHODS,
    load_samples,
    solve_arrays_and_save,
)
from ..kinematics import URDFKinematics


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve SO-ARM101 eye-in-hand or eye-to-hand calibration.")
    parser.add_argument("--samples", required=True)
    parser.add_argument("--mode", required=True, choices=("eye_in_hand", "eye_to_hand"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--method", default="PARK", choices=sorted(HAND_EYE_METHODS))
    parser.add_argument(
        "--config",
        help="Recompute FK from stored joint_positions_deg using robot.joint_zero_offsets_deg.",
    )
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite hand-eye result: {destination}. Use a versioned result path."
        )
    if args.config:
        payload = np.load(args.samples)
        if "joint_positions_deg" not in payload:
            raise ValueError("--config requires samples containing joint_positions_deg")
        robot = require_section(load_config(args.config), "robot")
        names = list(robot.get("joint_names", []))
        offsets = np.asarray(robot.get("joint_zero_offsets_deg", [0.0] * len(names)), dtype=np.float64)
        if offsets.shape != (len(names),):
            raise ValueError("robot.joint_zero_offsets_deg must match robot.joint_names")
        kinematics = URDFKinematics(
            str(robot["urdf_path"]),
            str(robot.get("target_frame", "gripper_frame_link")),
            names,
        )
        joints = np.asarray(payload["joint_positions_deg"], dtype=np.float64)
        base_tool = np.asarray(
            [kinematics.forward_kinematics(sample + offsets) for sample in joints], dtype=np.float64
        )
        residual = solve_arrays_and_save(
            base_tool,
            np.asarray(payload["T_camera_board"], dtype=np.float64),
            destination,
            args.mode,
            args.method,
            joint_zero_offsets_deg=offsets.tolist(),
            fk_recomputed_from_joint_samples=True,
        )
    else:
        base_tool, camera_board = load_samples(args.samples)
        residual = solve_arrays_and_save(base_tool, camera_board, destination, args.mode, args.method)
    print(f"Saved {destination}")
    print("Closure residual:", ", ".join(f"{name}={value:.6f}" for name, value in residual.items()))
    if residual["translation_rmse_m"] > 0.005 or residual["rotation_rmse_deg"] > 1.0:
        print("WARNING: closure residual is high. Use more diverse poses, verify URDF zero offsets, and recapture.")


if __name__ == "__main__":
    main()
