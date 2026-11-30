"""pi0.5 (openpi) on the SO101: dataset conversion and checkpoint probing.

Runs in the openpi virtualenv, which cannot be shared with OpenVLA-OFT (`openvla_oft/`). The
training config (`pi05_so101`) and its `SO101Inputs` transform live in the vendored openpi.

- `convert_v3_to_v21`  the v3.0 recording rewritten as v2.1: per-episode parquet, PNG frames
- `probe_pi05`         replay and vision-sensitivity checks of a trained checkpoint

Both take their folders from `raag.paths` (SO101_LEROBOT, SO101_LEROBOT_V21, SO101_HDF5_ABS,
PI05_SO101_RUN) and hold out the same episodes, the validation split of the absolute-target HDF5
export (`val_split`): never converted for training, and the probe's replay set.
"""
from __future__ import annotations

import json
from pathlib import Path


def val_split(hdf5_root) -> list[int]:
    """The export's validation episodes (its manifest.json, split "val")."""
    manifest = json.loads((Path(hdf5_root) / "manifest.json").read_text(encoding="utf-8"))
    return sorted(int(e["episode_index"]) for e in manifest["episodes"] if e["split"] == "val")
