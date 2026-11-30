from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..calibration.charuco import CharucoSpec, load_config, make_board, require_section
from ..calibration.transforms import load_transform_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit the tabletop plane in the SO-ARM101 base frame.")
    parser.add_argument("--samples", required=True, help="the archive of capture_table_samples")
    parser.add_argument("--config", required=True)
    parser.add_argument("--extrinsics", required=True, help="eye_to_hand JSON containing T_base_camera")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite table-plane result: {destination}. Use a versioned result path."
        )
    board = make_board(CharucoSpec.from_config(require_section(load_config(args.config), "charuco")))
    base_camera = load_transform_json(args.extrinsics, "T_base_camera")
    with np.load(args.samples, allow_pickle=False) as samples:
        base_boards = [base_camera @ pose for pose in samples["T_camera_board"]]
        capture_times = samples["capture_time_unix_s"].tolist()
    if len(base_boards) < 3:
        raise ValueError(f"Need at least 3 placements; received {len(base_boards)}")

    # Fit one plane (SVD) to every board corner of every placement, in base coordinates.
    board_points = np.asarray(board.getChessboardCorners(), dtype=np.float64)
    homogeneous = np.column_stack([board_points, np.ones(len(board_points))])
    point_groups = [(base_board @ homogeneous.T).T[:, :3] for base_board in base_boards]
    points = np.concatenate(point_groups, axis=0)
    centre = np.mean(points, axis=0)
    _, _, vh = np.linalg.svd(points - centre)
    normal = vh[-1]
    if normal[2] < 0:
        normal = -normal
    normal /= np.linalg.norm(normal)
    offset = -float(normal @ centre)
    signed_distances = points @ normal + offset
    result = {
        "convention": "Table plane is normal_base.dot(point_base) + offset_m = 0.",
        "normal_base": normal.tolist(),
        "offset_m": offset,
        "samples": len(base_boards),
        "points": len(points),
        "plane_fit_rmse_m": float(np.sqrt(np.mean(np.square(signed_distances)))),
        "plane_fit_max_abs_m": float(np.max(np.abs(signed_distances))),
        "board_origins_base_m": [transform[:3, 3].tolist() for transform in base_boards],
        "capture_time_unix_s": capture_times,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
