"""Patch an OpenVLA-OFT checkout for SO101: constants, dataset registration, finetune.py fixes.

    python -m real_robot.openvla_oft.scripts.apply_openvla_oft_so101 --openvla-oft <checkout>
    python -m real_robot.openvla_oft.scripts.apply_openvla_oft_so101 --openvla-oft <checkout> --check

Each edit replaces exactly one upstream anchor and is skipped when its result is already
present, so re-running on a patched checkout (the vendored one is) changes nothing. The patch
text below is what the checkout contains: edit it only together with the checkout.
"""

from __future__ import annotations

import argparse
from pathlib import Path

PATCH_MARKERS = {
    "prismatic/vla/constants.py": (
        'SO101_CONSTANTS = {',
        '"NUM_ACTIONS_CHUNK": 10',
        'elif "so101" in cmd_args:',
    ),
    "prismatic/vla/datasets/rlds/oxe/configs.py": ('"so101_raag_pick_place": {',),
    "prismatic/vla/datasets/rlds/oxe/transforms.py": ('"so101_raag_pick_place": aloha_dataset_transform',),
    "prismatic/vla/datasets/rlds/oxe/mixtures.py": ('"so101_raag_pick_place": [',),
    "vla-scripts/finetune.py": (
        "timeout=timedelta(seconds=NCCL_COLLECTIVE_TIMEOUT_S)",
        "is_step_boundary = batch_idx % cfg.grad_accumulation_steps == 0",
        "action_head = None",
        "if is_step_boundary and gradient_step_idx > 0 and log_step % cfg.save_freq == 0:",
        "if is_step_boundary and cfg.use_val_set and log_step > 0",
    ),
    "prismatic/vla/datasets/rlds/dataset.py": (
        'statistics_split = "train" if name == "so101_raag_pick_place" else "all"',
    ),
    "prismatic/vla/datasets/datasets.py": (
        'if actions.ndim == 3 and actions.shape[0] == 1:',
        '0 if self.data_mix == "so101_raag_pick_place" else NUM_ACTIONS_CHUNK - 1',
    ),
    "prismatic/vla/datasets/rlds/utils/data_utils.py": (
        "if actions.ndim == 3:",
        "actions = actions.reshape(-1, actions.shape[-1])",
    ),
}


def _replace_once(path: Path, old: str, new: str, check_only: bool) -> bool:
    text = path.read_text(encoding="utf-8")
    if new in text:
        print(f"already patched: {path}")
        return False
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected one patch anchor in {path}, found {count}. Upstream OpenVLA-OFT may have changed.")
    if not check_only:
        path.write_text(text.replace(old, new), encoding="utf-8")
    print(f"{'would patch' if check_only else 'patched'}: {path}")
    return True


def patch_checkout(root: Path, check_only: bool = False) -> None:
    constants = root / "prismatic/vla/constants.py"
    materialize = root / "prismatic/vla/datasets/rlds/oxe/materialize.py"
    configs = root / "prismatic/vla/datasets/rlds/oxe/configs.py"
    transforms = root / "prismatic/vla/datasets/rlds/oxe/transforms.py"
    mixtures = root / "prismatic/vla/datasets/rlds/oxe/mixtures.py"
    dataset = root / "prismatic/vla/datasets/rlds/dataset.py"
    datasets = root / "prismatic/vla/datasets/datasets.py"
    data_utils = root / "prismatic/vla/datasets/rlds/utils/data_utils.py"
    for path in (
        constants,
        materialize,
        configs,
        transforms,
        mixtures,
        dataset,
        datasets,
        data_utils,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Not an OpenVLA-OFT checkout or missing file: {path}")

    if check_only:
        problems = []
        for relative, markers in PATCH_MARKERS.items():
            text = (root / relative).read_text(encoding="utf-8")
            problems.extend(
                f"{relative}: missing {marker!r}" for marker in markers if marker not in text
            )
        materialize_text = materialize.read_text(encoding="utf-8")
        if "ActionEncoding.JOINT_POS," not in materialize_text:
            problems.append("materialize.py: JOINT_POS is not enabled")
        finetune_text = (root / "vla-scripts/finetune.py").read_text(encoding="utf-8")
        if "image_aug=False," not in finetune_text:
            problems.append("finetune.py: validation augmentation is not disabled")
        if "seed: int = 7" not in finetune_text or "torch.manual_seed(cfg.seed)" not in finetune_text:
            problems.append("finetune.py: reproducibility seed patch is missing")
        if problems:
            raise RuntimeError("SO101 OpenVLA-OFT patch is incomplete:\n" + "\n".join(problems))
        print(f"SO101 OpenVLA-OFT patch verified: {root}")
        return

    _replace_once(
        constants,
        '''BRIDGE_CONSTANTS = {
    "NUM_ACTIONS_CHUNK": 5,
    "ACTION_DIM": 7,
    "PROPRIO_DIM": 7,
    "ACTION_PROPRIO_NORMALIZATION_TYPE": NormalizationType.BOUNDS_Q99,
}
''',
        '''BRIDGE_CONSTANTS = {
    "NUM_ACTIONS_CHUNK": 5,
    "ACTION_DIM": 7,
    "PROPRIO_DIM": 7,
    "ACTION_PROPRIO_NORMALIZATION_TYPE": NormalizationType.BOUNDS_Q99,
}

SO101_CONSTANTS = {
    # One second of commands at the 10 Hz SO101 collection/control rate.
    "NUM_ACTIONS_CHUNK": 10,
    "ACTION_DIM": 6,
    "PROPRIO_DIM": 6,
    # Anchored chunks contain rare hard-stop outliers. Robust bounds keep the
    # 256-bin discrete head's physical resolution useful for the central 98%.
    "ACTION_PROPRIO_NORMALIZATION_TYPE": NormalizationType.BOUNDS_Q99,
}
''',
        check_only,
    )
    _replace_once(
        constants,
        '''    elif "bridge" in cmd_args:
        return "BRIDGE"
    else:
''',
        '''    elif "bridge" in cmd_args:
        return "BRIDGE"
    elif "so101" in cmd_args:
        return "SO101"
    else:
''',
        check_only,
    )
    _replace_once(
        constants,
        '''elif ROBOT_PLATFORM == "BRIDGE":
    constants = BRIDGE_CONSTANTS
''',
        '''elif ROBOT_PLATFORM == "BRIDGE":
    constants = BRIDGE_CONSTANTS
elif ROBOT_PLATFORM == "SO101":
    constants = SO101_CONSTANTS
''',
        check_only,
    )
    _replace_once(
        materialize,
        '''    if dataset_kwargs["action_encoding"] not in [ActionEncoding.EEF_POS, ActionEncoding.EEF_R6, ActionEncoding.JOINT_POS_BIMANUAL]:
        raise ValueError(f"Cannot load `{dataset_name}`; only EEF_POS & EEF_R6 & JOINT_POS_BIMANUAL actions supported!")
''',
        '''    if dataset_kwargs["action_encoding"] not in [ActionEncoding.EEF_POS, ActionEncoding.EEF_R6, ActionEncoding.JOINT_POS, ActionEncoding.JOINT_POS_BIMANUAL]:
        raise ValueError(f"Cannot load `{dataset_name}`; unsupported action encoding")
''',
        check_only,
    )
    _replace_once(
        materialize,
        '''    elif dataset_kwargs["action_encoding"] is ActionEncoding.JOINT_POS_BIMANUAL:
        dataset_kwargs["absolute_action_mask"] = [True] * 14
        dataset_kwargs["action_normalization_mask"] = [True] * 14
''',
        '''    elif dataset_kwargs["action_encoding"] is ActionEncoding.JOINT_POS:
        dataset_kwargs["absolute_action_mask"] = [True] * ACTION_DIM
        dataset_kwargs["action_normalization_mask"] = [True] * ACTION_DIM
    elif dataset_kwargs["action_encoding"] is ActionEncoding.JOINT_POS_BIMANUAL:
        dataset_kwargs["absolute_action_mask"] = [True] * 14
        dataset_kwargs["action_normalization_mask"] = [True] * 14
''',
        check_only,
    )
    _replace_once(
        configs,
        '''    ### ALOHA fine-tuning datasets
''',
        '''    ### SO101 real-robot fine-tuning dataset
    "so101_raag_pick_place": {
        "image_obs_keys": {"primary": "image", "secondary": None, "wrist": "wrist_image"},
        "depth_obs_keys": {"primary": None, "secondary": None, "wrist": None},
        "state_obs_keys": ["state"],
        "state_encoding": StateEncoding.JOINT,
        "action_encoding": ActionEncoding.JOINT_POS,
    },
    ### ALOHA fine-tuning datasets
''',
        check_only,
    )
    _replace_once(
        transforms,
        '''    ### ALOHA fine-tuning datasets
    "aloha1_fold_shorts_20_demos": aloha_dataset_transform,
''',
        '''    ### SO101 real-robot fine-tuning dataset (already in canonical format)
    "so101_raag_pick_place": aloha_dataset_transform,
    ### ALOHA fine-tuning datasets
    "aloha1_fold_shorts_20_demos": aloha_dataset_transform,
''',
        check_only,
    )
    _replace_once(
        mixtures,
        '''    # === ALOHA Fine-Tuning Datasets ===
''',
        '''    # === SO101 Real-Robot Fine-Tuning Dataset ===
    "so101_raag_pick_place": [
        ("so101_raag_pick_place", 1.0),
    ],

    # === ALOHA Fine-Tuning Datasets ===
''',
        check_only,
    )
    _replace_once(
        root / "vla-scripts/finetune.py",
        '''            image_aug=cfg.image_aug,
            train=False,
''',
        '''            # Validation must be deterministic and reflect the recorded distribution.
            image_aug=False,
            train=False,
''',
        check_only,
    )
    _replace_once(
        root / "vla-scripts/finetune.py",
        '''import os
import time
''',
        '''import os
import random
import time
''',
        check_only,
    )
    _replace_once(
        root / "vla-scripts/finetune.py",
        '''import draccus
import torch
''',
        '''import draccus
import numpy as np
import torch
''',
        check_only,
    )
    _replace_once(
        root / "vla-scripts/finetune.py",
        '''    run_root_dir: Path = Path("runs")                # Path to directory to store logs & checkpoints
    shuffle_buffer_size: int = 100_000               # Dataloader shuffle buffer size (can reduce if OOM errors occur)
''',
        '''    run_root_dir: Path = Path("runs")                # Path to directory to store logs & checkpoints
    shuffle_buffer_size: int = 100_000               # Dataloader shuffle buffer size (can reduce if OOM errors occur)
    seed: int = 7                                    # Base seed (DDP model initialization is synchronized)
''',
        check_only,
    )
    _replace_once(
        root / "vla-scripts/finetune.py",
        '''    torch.cuda.set_device(device_id)
    torch.cuda.empty_cache()
''',
        '''    torch.cuda.set_device(device_id)
    torch.cuda.empty_cache()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
''',
        check_only,
    )
    # NCCL timeout patch: it does not reach the NCCL watchdog; kept to match the vendored checkout.
    _replace_once(
        root / "vla-scripts/finetune.py",
        """import draccus
import numpy as np
import torch
""",
        """from datetime import timedelta

import draccus
import numpy as np
import torch

# The collective timeout, so ranks waiting at the checkpoint barrier outlast a slow write (NCCL's default is 10
# minutes); it has not been seen to reach NCCL's watchdog, so check the timeout NCCL reports before a multi-GPU run.
NCCL_COLLECTIVE_TIMEOUT_S = 7200
""",
        check_only,
    )
    # Gate checkpoint saves and validation on the accumulation boundary (no change when N = 1).
    _replace_once(
        root / "vla-scripts/finetune.py",
        """            # Optimizer and LR scheduler step
            if (batch_idx + 1) % cfg.grad_accumulation_steps == 0:
""",
        """            # Optimizer and LR scheduler step
            # `gradient_step_idx` takes its new value on the FIRST micro-batch of a window, and
            # the loop's `log_step == max_steps` break fires there too. Gating on the LAST
            # micro-batch would therefore skip the final checkpoint entirely -- the schedule's
            # `max_steps % save_freq == 0` check exists precisely to guarantee that save.
            is_step_boundary = batch_idx % cfg.grad_accumulation_steps == 0
            if (batch_idx + 1) % cfg.grad_accumulation_steps == 0:
""",
        check_only,
    )
    _replace_once(
        root / "vla-scripts/finetune.py",
        """            if gradient_step_idx > 0 and log_step % cfg.save_freq == 0:
""",
        """            if is_step_boundary and gradient_step_idx > 0 and log_step % cfg.save_freq == 0:
""",
        check_only,
    )
    _replace_once(
        root / "vla-scripts/finetune.py",
        """            if cfg.use_val_set and log_step > 0 and log_step % cfg.val_freq == 0:
""",
        """            if is_step_boundary and cfg.use_val_set and log_step > 0 and log_step % cfg.val_freq == 0:
""",
        check_only,
    )
    _replace_once(
        root / "vla-scripts/finetune.py",
        """    # If applicable, instantiate continuous action head for L1 regression
    if cfg.use_l1_regression:
""",
        """    # Upstream binds action_head only inside the two continuous branches, then passes it
    # unconditionally to run_forward_pass, so the discrete next-token head -- which upstream
    # otherwise supports, and which save_training_checkpoint already guards with
    # `action_head is not None` -- dies with UnboundLocalError before the first step.
    action_head = None

    # If applicable, instantiate continuous action head for L1 regression
    if cfg.use_l1_regression:
""",
        check_only,
    )
    _replace_once(
        root / "vla-scripts/finetune.py",
        """    distributed_state = PartialState()
""",
        """    # PartialState forwards **kwargs straight to torch.distributed.init_process_group.
    distributed_state = PartialState(timeout=timedelta(seconds=NCCL_COLLECTIVE_TIMEOUT_S))
""",
        check_only,
    )
    _replace_once(
        dataset,
        '''    elif dataset_statistics is None:
        full_dataset = dl.DLataset.from_rlds(
            builder, split="all", shuffle=False, num_parallel_reads=num_parallel_reads
        ).traj_map(restructure, num_parallel_calls)
        # tries to load from cache, otherwise computes on the fly
        dataset_statistics = get_dataset_statistics(
            full_dataset,
            hash_dependencies=(
                str(builder.info),
                str(state_obs_keys),
''',
        '''    elif dataset_statistics is None:
        # Keep held-out SO101 episodes out of action/proprio normalization statistics.
        statistics_split = "train" if name == "so101_raag_pick_place" else "all"
        full_dataset = dl.DLataset.from_rlds(
            builder, split=statistics_split, shuffle=False, num_parallel_reads=num_parallel_reads
        ).traj_map(restructure, num_parallel_calls)
        # tries to load from cache, otherwise computes on the fly
        dataset_statistics = get_dataset_statistics(
            full_dataset,
            hash_dependencies=(
                str(builder.info),
                statistics_split,
                str(state_obs_keys),
''',
        check_only,
    )
    _replace_once(
        datasets,
        '''        dataset_name, current_action = rlds_batch["dataset_name"], rlds_batch["action"][0]
        img = Image.fromarray(rlds_batch["observation"]["image_primary"][0])
        lang = rlds_batch["task"]["language_instruction"].decode().lower()
        actions = rlds_batch["action"]
''',
        '''        dataset_name = rlds_batch["dataset_name"]
        actions = rlds_batch["action"]
        # SO101 v2 stores an already anchored [10,6] chunk at every sample. The
        # generic RLDS chunker adds a singleton window dimension; remove only that
        # dimension instead of treating the horizons as future samples.
        if actions.ndim == 3 and actions.shape[0] == 1:
            actions = actions[0]
        current_action = actions[0]
        img = Image.fromarray(rlds_batch["observation"]["image_primary"][0])
        lang = rlds_batch["task"]["language_instruction"].decode().lower()
''',
        check_only,
    )
    _replace_once(
        datasets,
        '''        future_actions = rlds_batch["action"][1:]
''',
        '''        future_actions = actions[1:]
''',
        check_only,
    )
    _replace_once(
        datasets,
        '''                future_action_window_size=NUM_ACTIONS_CHUNK-1,      # For action chunking
''',
        '''                future_action_window_size=(
                    0 if self.data_mix == "so101_raag_pick_place" else NUM_ACTIONS_CHUNK - 1
                ),                                                   # SO101 v2 is pre-chunked
''',
        check_only,
    )
    _replace_once(
        data_utils,
        '''    actions, proprios = np.concatenate(actions), np.concatenate(proprios)
''',
        '''    actions, proprios = np.concatenate(actions), np.concatenate(proprios)
    # Precomputed action chunks have shape [samples, horizon, action_dim]. Use
    # shared per-joint statistics across horizons so one action-token vocabulary
    # has the same physical meaning at every step.
    if actions.ndim == 3:
        actions = actions.reshape(-1, actions.shape[-1])
''',
        check_only,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply the 6D dual-camera SO101 adapter to OpenVLA-OFT.")
    parser.add_argument("--openvla-oft", required=True, type=Path)
    parser.add_argument(
        "--check", action="store_true", help="Require an already-patched checkout; do not write"
    )
    args = parser.parse_args()
    patch_checkout(args.openvla_oft.resolve(), check_only=args.check)


if __name__ == "__main__":
    main()
