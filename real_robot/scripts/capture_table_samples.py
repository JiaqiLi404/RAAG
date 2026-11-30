from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from ..calibration.charuco import (
    CharucoSpec,
    all_corners,
    estimate_board_pose,
    load_config,
    load_intrinsics,
    make_board,
    require_section,
)
from ..calibration.transforms import transform_from_rvec_tvec


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture placements of the flat board on the table, for its plane.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--intrinsics", required=True)
    parser.add_argument("--output", required=True, help="Output .npz sample archive")
    parser.add_argument("--camera", type=int, help="Override camera.device")
    parser.add_argument("--min-samples", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.min_samples <= args.max_samples:
        raise ValueError("Require 1 <= min-samples <= max-samples")
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite table samples: {destination}. Use a versioned path.")
    config = load_config(args.config)
    spec = CharucoSpec.from_config(require_section(config, "charuco"))
    camera_config = require_section(config, "camera")
    camera_matrix, distortion = load_intrinsics(args.intrinsics)
    board = make_board(spec)
    device = int(camera_config["device"] if args.camera is None else args.camera)
    capture = cv2.VideoCapture(device, cv2.CAP_DSHOW)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(camera_config.get("width", 1280)))
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(camera_config.get("height", 720)))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open camera {device}")
    print("SPACE keeps a placement of the flat board; q ends once there are enough; ESC twice gives up.")
    camera_boards: list[np.ndarray] = []
    image_corners: list[np.ndarray] = []
    capture_times: list[float] = []
    status, asked = "", False
    try:
        while len(camera_boards) < args.max_samples:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Camera read failed")
            pose = estimate_board_pose(frame, board, camera_matrix, distortion, spec.min_corners)
            preview = frame.copy()
            if pose is not None:
                rvec, tvec, corners, ids = pose
                cv2.aruco.drawDetectedCornersCharuco(preview, corners.astype("float32"), ids)
                cv2.drawFrameAxes(preview, camera_matrix, distortion, rvec, tvec, 0.04)
            cv2.putText(
                preview,
                f"SPACE: keep this place | q: end | {len(camera_boards)}/{args.max_samples}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                (0, 220, 0) if pose else (0, 0, 255),
                2,
            )
            if status:
                cv2.putText(preview, status, (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.imshow("Table plane calibration", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 and asked:
                raise SystemExit("Given up: nothing was saved.")
            if key != 255:
                asked = key == 27
                status = f"ESC again gives up the {len(camera_boards)} places of this time" if asked else ""
            if key == ord("q"):
                if len(camera_boards) >= args.min_samples:
                    break
                status = f"{len(camera_boards)} of at least {args.min_samples} places (ESC twice gives up)"
            if key == ord(" ") and pose is not None:
                camera_boards.append(transform_from_rvec_tvec(pose[0], pose[1]))
                image_corners.append(all_corners(board, pose[2], pose[3]))
                capture_times.append(time.time())
                print(f"Kept placement {len(camera_boards)}")
    finally:
        capture.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        T_camera_board=np.asarray(camera_boards),
        corners=np.asarray(image_corners),   # the poses can be computed again under another lens
        capture_time_unix_s=np.asarray(capture_times),
    )
    print(f"Saved {len(camera_boards)} placements to {destination}")


if __name__ == "__main__":
    main()
