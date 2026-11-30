"""Build the SO101 RLDS dataset through the TFDS builder; the `tfds` CLI would import apache_beam.

    SO101_RAAG_HDF5_ROOT=<HDF5 export> \\
      python -m real_robot.openvla_oft.build_so101_rlds --data-dir /path/to/rlds
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

BUILDER_PACKAGE = (
    Path(__file__).resolve().parent / "rlds_builder" / "so101_raag_pick_place"
)


def build(data_dir: Path) -> dict[str, object]:
    """Prepare the dataset into `data_dir` and return a short summary."""
    # The builder package is not installed: import it from its parent directory.
    parent = str(BUILDER_PACKAGE.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    from so101_raag_pick_place import So101RaagPickPlace  # noqa: PLC0415

    builder = So101RaagPickPlace(data_dir=str(data_dir))
    builder.download_and_prepare()
    info = builder.info
    return {
        "name": info.name,
        "version": str(info.version),
        "data_dir": str(data_dir),
        "splits": {name: int(split.num_examples) for name, split in info.splits.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=os.environ.get("RLDS_ROOT"),
        help="TFDS data_dir; defaults to $RLDS_ROOT",
    )
    args = parser.parse_args()
    if args.data_dir is None:
        parser.error("--data-dir is required unless RLDS_ROOT is set")
    if not os.environ.get("SO101_RAAG_HDF5_ROOT"):
        parser.error("Set SO101_RAAG_HDF5_ROOT to the exported HDF5 directory")

    summary = build(Path(args.data_dir).resolve())
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
