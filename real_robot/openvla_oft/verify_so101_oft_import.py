"""Assert that the `prismatic` training will import is the patched SO101 checkout.

Run it with the training command's environment and working directory; it leaves sys.path alone.

    python -m real_robot.openvla_oft.verify_so101_oft_import --openvla-oft-root <checkout>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openvla-oft-root", required=True, type=Path)
    parser.add_argument("--dataset-name", default="so101_raag_pick_place")
    parser.add_argument("--chunk-size", type=int, default=10)
    args = parser.parse_args()

    root = args.openvla_oft_root.resolve()
    problems: list[str] = []

    import prismatic

    resolved = Path(prismatic.__file__).resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        problems.append(
            f"prismatic resolves to {resolved}, which is outside the patched checkout {root}. "
            "Put the checkout ahead of site-packages on PYTHONPATH, or reinstall it editable "
            "(pip install -e); patching the checkout has no effect otherwise."
        )

    # This script's path contains "so101", so constants.py's argv sniffing selects SO101.
    from prismatic.vla.constants import (
        ACTION_DIM,
        ACTION_PROPRIO_NORMALIZATION_TYPE,
        NUM_ACTIONS_CHUNK,
        PROPRIO_DIM,
        ROBOT_PLATFORM,
    )

    if ROBOT_PLATFORM != "SO101":
        problems.append(f"embodiment resolved to {ROBOT_PLATFORM!r}, expected 'SO101'")
    if ACTION_DIM != 6 or PROPRIO_DIM != 6:
        problems.append(f"ACTION_DIM={ACTION_DIM}, PROPRIO_DIM={PROPRIO_DIM}, expected 6 and 6")
    if NUM_ACTIONS_CHUNK != args.chunk_size:
        problems.append(f"NUM_ACTIONS_CHUNK={NUM_ACTIONS_CHUNK}, expected {args.chunk_size}")
    if "BOUNDS_Q99" not in str(ACTION_PROPRIO_NORMALIZATION_TYPE).upper():
        problems.append(
            f"normalization is {ACTION_PROPRIO_NORMALIZATION_TYPE}, expected BOUNDS_Q99"
        )

    from prismatic.vla.datasets.rlds.oxe.configs import OXE_DATASET_CONFIGS
    from prismatic.vla.datasets.rlds.oxe.transforms import (
        OXE_STANDARDIZATION_TRANSFORMS,
    )

    if args.dataset_name not in OXE_DATASET_CONFIGS:
        problems.append(f"{args.dataset_name!r} missing from OXE_DATASET_CONFIGS")
    if args.dataset_name not in OXE_STANDARDIZATION_TRANSFORMS:
        problems.append(f"{args.dataset_name!r} missing from OXE_STANDARDIZATION_TRANSFORMS")

    if problems:
        raise RuntimeError(
            "The prismatic that training would import is not the patched SO101 checkout:\n  "
            + "\n  ".join(problems)
        )

    print(
        json.dumps(
            {
                "status": "pass",
                "prismatic": str(resolved),
                "robot_platform": ROBOT_PLATFORM,
                "action_dim": ACTION_DIM,
                "proprio_dim": PROPRIO_DIM,
                "chunk_size": NUM_ACTIONS_CHUNK,
                "normalization": str(ACTION_PROPRIO_NORMALIZATION_TYPE),
                "dataset_registered": args.dataset_name,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
