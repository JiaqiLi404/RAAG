"""Record what a checkpoint was trained on in ``raag_training.json``, next to the checkpoint.

deploy_so101 checks its action space and head; materialize_checkpoint reads initialized_from.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from .delta_guidance import DELTA_REFERENCE

HEADS = {"l1": "continuous", "diffusion": "continuous", "discrete": "discrete"}


def sidecar_payload(config_path: Path, manifest_path: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    representation = str(config["model"].get("action_representation", "l1"))
    if representation not in HEADS:
        raise SystemExit(f"unknown action_representation {representation!r}")
    action_space = str(manifest.get("action_space", "absolute"))
    expected_action_space = config.get("data", {}).get("action_space")
    if expected_action_space is not None and action_space != expected_action_space:
        raise SystemExit(
            f"training config expects action_space={expected_action_space!r}, "
            f"manifest declares {action_space!r}"
        )
    expected_chunk_size = int(config["data"]["action_chunk_size"])
    if action_space == "delta":
        if manifest.get("delta_reference") != DELTA_REFERENCE:
            raise SystemExit(
                "training manifest has an incompatible delta reference: "
                f"{manifest.get('delta_reference')!r}"
            )
        if int(manifest.get("action_chunk_size") or 0) != expected_chunk_size:
            raise SystemExit(
                "training manifest action chunk does not match config: "
                f"{manifest.get('action_chunk_size')!r} != {expected_chunk_size}"
            )
    payload = {
        "experiment": config["experiment"]["name"],
        "action_space": action_space,
        "delta_reference": manifest.get("delta_reference"),
        "action_chunk_size": manifest.get("action_chunk_size"),
        "action_representation": representation,
        "action_head": HEADS[representation],
        "action_semantics": manifest.get("action_semantics"),
        "dataset_episodes": len(manifest.get("episodes", [])),
        "dataset_counts": manifest.get("counts"),
        "training_config": str(config_path),
        "export_manifest": str(manifest_path),
    }
    init_from = config["model"].get("init_from")
    if init_from:
        # An --init-from run's adapter is merged onto this checkpoint, not onto openvla-7b.
        payload["initialized_from"] = {
            "run": str(init_from["run"]),
            "step": int(init_from["step"]),
        }
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        type=Path,
        help="checkpoint directory to write into; repeatable",
    )
    args = parser.parse_args()

    payload = sidecar_payload(args.config, args.manifest)
    for directory in args.checkpoint:
        if not directory.is_dir():
            print(f"[sidecar] skipping, not a directory: {directory}")
            continue
        target = directory / "raag_training.json"
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[sidecar] wrote {target}")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
