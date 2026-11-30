"""Where models, data and outputs live: every path RAAG reads resolves through ``path(KEY)``.

    RAAG_<KEY>=/some/path     overrides one key

The default layout keeps everything inside the checkout: models under models/, datasets under data/, outputs under
outputs/, vendored code under third_party/.
"""
from __future__ import annotations

import os
from pathlib import Path


def _find_repo_root() -> str:
    """The checkout this module lives in: the nearest ancestor holding ``pyproject.toml``."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return str(parent)
    return str(here.parents[1])   # raag/paths.py -> the checkout


REPO_ROOT = _find_repo_root()
_VENDORED_RL4VLA_MS = f"{REPO_ROOT}/third_party/RL4VLA/ManiSkill"   # the RL4VLA ManiSkill fork, fetched into third_party
_MODELS, _DATA, _OUT, _SO101 = (f"{REPO_ROOT}/{d}" for d in ("models", "data", "outputs", "real_robot/outputs"))

# The path of every file and folder, by its path key. To use a copy you already have, replace the path in its line
# (docs/DATA.md).
DEFAULT = {
    "OUTPUTS": _OUT,                                         # memory/, runs/ and data/ (the output tree, below)
    "FAILURE_BENCH": f"{_OUT}/data/FailureBench",            # FailureBench's states (scripts.collect_failures)
    # the ManiSkill OpenVLA-OFT policies (RLinf releases: the base is Main with its LoRA merged; PPO, GRPO)
    "OFT_PPO": f"{_MODELS}/RLinf-OpenVLAOFT-PPO-ManiSkill3-25ood",
    "OFT_GRPO": f"{_MODELS}/RLinf-OpenVLAOFT-GRPO-ManiSkill3-25ood",
    "OFT_BASE_MAIN": f"{_MODELS}/RLinf-OpenVLAOFT-ManiSkill-Base-Main",
    "OFT_BASE_LORA": f"{_MODELS}/RLinf-OpenVLAOFT-ManiSkill-Base-Lora",
    # the SIMPLER policies and the crop encoder of the policies without their own embeddings
    "OPENVLA_7B": f"{_MODELS}/openvla-7b",
    "SPATIALVLA_BRIDGE": f"{_MODELS}/spatialvla-4b-224-sft-bridge",
    "DINOV2_SMALL": f"{_MODELS}/dinov2-small",
    "RL4VLA_MS": _VENDORED_RL4VLA_MS,
    # SAM 3 for tracking and the detector fine-tuned on LIBERO, ManiSkill3 and SimplerEnv memories
    "SAM3": f"{_MODELS}/sam3",
    "SAM3_FT": f"{_MODELS}/sam3_finetuned",
    # the SO-ARM101: its recordings and exports, pi0.5's v2.1 copy and run, the OFT runs, the memory
    "SO101_OUTPUTS": _SO101,
    "SO101_LEROBOT": f"{_SO101}/datasets/so101_raag_pick_place",
    "SO101_HDF5": f"{_SO101}/datasets/so101_raag_hdf5_v2_delta",
    "SO101_LEROBOT_V21": f"{_SO101}/datasets/so101_raag_lerobot_v21",
    "SO101_HDF5_ABS": f"{_SO101}/datasets/so101_raag_hdf5",
    "PI05_SO101_RUN": f"{_SO101}/weights/pi05_so101_v1",
    "SO101_WEIGHTS": f"{_SO101}/weights",
    "SO101_MERGED": f"{_SO101}/merged_weights",
    "SO101_MEMORY": f"{_SO101}/memory_bank",
    # the LIBERO harness (its memory and runs: the output tree's dataset "libero"): the LIBERO-Recovery (@8c175c7) and
    # LIBERO-Plus (@4976dc3) checkouts, the demonstrations, the MuJoCo 3.3.2 side folder, openpi's tokenizer cache and
    # the policy servers' checkpoints
    "LIBERO_RECOVERY_ROOT": f"{REPO_ROOT}/third_party/LIBERO-Recovery",
    "LIBERO_PLUS_ROOT": f"{REPO_ROOT}/third_party/LIBERO-plus",
    "LIBERO_DATASETS": f"{_DATA}/libero",
    "MUJOCO332_OVERLAY": f"{REPO_ROOT}/third_party/pyoverlay_mujoco332",
    "OPENPI_DATA_HOME": f"{_MODELS}/.openpi",
    "PI05_LIBERO_CKPT": f"{_MODELS}/pi05_libero_pytorch",
    "PI0_LIBERO_CKPT": f"{_MODELS}/pi0_libero_pytorch",
    "OFT_LIBERO_CKPT": f"{_MODELS}/openvla-7b-oft-finetuned-libero-spatial-object-goal-10",
}

def path(key: str) -> str:
    """Resolve a path KEY: the per-key override ``RAAG_<KEY>`` wins, otherwise use the checkout default."""
    key = key.upper()
    override = os.environ.get(f"RAAG_{key}")
    if override:
        return override
    if key not in DEFAULT:
        raise KeyError(f"Unknown path key {key!r}; choose from {sorted(DEFAULT)}")
    return DEFAULT[key]


# ---- the output tree, under OUTPUTS, a folder per dataset in each of
#   memory/<dataset>/   the memory (<tag>/<split>; LIBERO: its banks and recordings) and what is built from it (the
#                       RT-Cache index, the gripper anchor)
#   runs/<dataset>/     the evaluations' records (LIBERO: <policy>/<tag>/<suite>)
# and data/FailureBench (the FAILURE_BENCH key). The dataset is RAAG_DATASET (default maniskill_25main; also
# simpler_bridge, so101_real); the LIBERO harness's is "libero".
DEFAULT_DATASET = "maniskill_25main"


def active_dataset() -> str:
    return os.environ.get("RAAG_DATASET", DEFAULT_DATASET)


def memory_root(dataset: str | None = None) -> str:
    """outputs/memory/<dataset>."""
    return os.path.join(path("OUTPUTS"), "memory", dataset or active_dataset())


def runs_root(dataset: str | None = None) -> str:
    """outputs/runs/<dataset>."""
    return os.path.join(path("OUTPUTS"), "runs", dataset or active_dataset())


def runs_dir(*parts: str, dataset: str | None = None) -> str:
    """A folder under runs_root(dataset), created on demand."""
    d = os.path.join(runs_root(dataset), *parts)
    os.makedirs(d, exist_ok=True)
    return d
