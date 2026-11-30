from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from ..calibration.charuco import (
    CharucoSpec,
    detect_charuco,
    load_config,
    make_board,
    require_section,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactively capture diverse ChArUco views for intrinsics.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True, help="Directory to receive calibration images")
    parser.add_argument("--camera", type=int, help="Override camera.device in YAML")
    parser.add_argument("--max-images", type=int, default=35)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to an interrupted capture directory instead of refusing existing images.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    spec = CharucoSpec.from_config(require_section(config, "charuco"))
    camera_config = require_section(config, "camera")
    device = int(camera_config["device"] if args.camera is None else args.camera)
    board = make_board(spec)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    existing = sorted(output.glob("charuco_*.png"))
    if existing and not args.resume:
        raise FileExistsError(
            f"{output} already contains {len(existing)} ChArUco images. "
            "Use --resume to append without overwriting them."
        )
    next_index = max((int(path.stem.rsplit("_", 1)[1]) for path in existing), default=-1) + 1

    capture = cv2.VideoCapture(device, cv2.CAP_DSHOW)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(camera_config.get("width", 1280)))
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(camera_config.get("height", 720)))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open camera {device}")
    saved = len(existing)
    taken: list[Path] = []
    status, asked = "", False
    print("SPACE: save a valid view | q: end | ESC twice: give up. Capture 25-35 varied, tilted views.")
    try:
        while saved < args.max_images:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Camera read failed")
            preview = frame.copy()
            detection = detect_charuco(frame, board, spec.min_corners)
            valid = detection is not None
            if valid:
                corners, ids = detection
                cv2.aruco.drawDetectedCornersCharuco(preview, corners.astype("float32"), ids)
            text = f"valid={valid}  saved={saved}/{args.max_images}"
            cv2.putText(preview, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0) if valid else (0, 0, 255), 2)
            if status:
                cv2.putText(preview, status, (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow("ChArUco intrinsic capture", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == 27 and asked:
                for path in taken:
                    path.unlink()
                raise SystemExit("Given up: the pictures of this time are gone, the others are as they were.")
            if key != 255:
                asked = key == 27
                status = f"ESC again gives up the {len(taken)} pictures of this time" if asked else ""
            if key == ord(" "):
                if not valid:
                    print("Not saved: too few corners or a degenerate board view.")
                    continue
                filename = output / f"charuco_{next_index:03d}.png"
                if not cv2.imwrite(str(filename), frame):
                    raise RuntimeError(f"Failed to write {filename}")
                saved += 1
                next_index += 1
                taken.append(filename)
                print(f"Saved {filename}")
    finally:
        capture.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
    print(f"Saved {saved} usable images to {output}")


if __name__ == "__main__":
    main()
