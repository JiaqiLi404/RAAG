from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from ..calibration.charuco import (
    CharucoSpec,
    calibrate_intrinsics,
    load_config,
    require_section,
    save_intrinsics,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate a camera from captured ChArUco images.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--images", required=True, help="Directory containing PNG/JPG ChArUco images")
    parser.add_argument("--output", required=True, help="Output intrinsics JSON")
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite intrinsics: {destination}. Use a new profile or filename."
        )

    spec = CharucoSpec.from_config(require_section(load_config(args.config), "charuco"))
    paths = sorted(path for path in Path(args.images).iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not paths:
        raise FileNotFoundError(f"No calibration images in {args.images}")
    images = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in paths]
    result, _ = calibrate_intrinsics(images, spec)
    save_intrinsics(destination, result)
    print(
        f"Saved {args.output}: {result['accepted_views']} views, RMS={result['rms_reprojection_error_px']:.3f}px, "
        f"mean={result['mean_reprojection_error_px']:.3f}px"
    )
    if result["mean_reprojection_error_px"] > 0.5:
        print("WARNING: mean error exceeds 0.5 px. Recheck board dimensions and capture more tilted edge/corner views.")


if __name__ == "__main__":
    main()
