"""Validated launcher for the official OpenVLA-OFT SO101 fine-tuning entrypoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..so101 import REPO_ROOT, load_yaml, sha256_file
from .delta_guidance import DELTA_REFERENCE

DEFAULT_CONFIG = REPO_ROOT / "real_robot/configs/training/so101_oft_disc_delta80.yaml"
DEFAULT_OFT_ROOT = REPO_ROOT / "third_party/openvla-oft"


def _oft_source_fingerprint(root: Path) -> str:
    """Fingerprint the exact training/data path, including local SO101 patches."""
    relatives = [
        "vla-scripts/finetune.py",
        "prismatic/vla/constants.py",
        "prismatic/vla/datasets/datasets.py",
        "prismatic/vla/datasets/rlds/dataset.py",
        "prismatic/vla/datasets/rlds/utils/data_utils.py",
        "prismatic/vla/datasets/rlds/traj_transforms.py",
        "prismatic/vla/datasets/rlds/oxe/configs.py",
        "prismatic/vla/datasets/rlds/oxe/materialize.py",
        "prismatic/vla/datasets/rlds/oxe/mixtures.py",
        "prismatic/vla/datasets/rlds/oxe/transforms.py",
        "prismatic/models/action_heads.py",
        "prismatic/extern/hf/modeling_prismatic.py",
    ]
    digest = hashlib.sha256()
    for relative in relatives:
        path = root / relative
        digest.update(relative.encode("utf-8"))
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def validate_training_contract(
    config: dict[str, Any], oft_root: Path | None = None
) -> None:
    """Reject architecture choices that would silently change the SO101 policy."""
    data = config["data"]
    model = config["model"]
    expected = {
        "fps": 10,
        "num_images_in_input": 2,
        "action_dim": 6,
        "proprio_dim": 6,
        "action_chunk_size": 10,
    }
    problems = [
        f"data.{key} must be {value}"
        for key, value in expected.items()
        if data.get(key) != value
    ]
    if model.get("use_l1_regression") and model.get("use_diffusion"):
        problems.append("model cannot enable L1 regression and diffusion together")
    representation = str(model.get("action_representation", "l1"))
    expected_flags = {
        "l1": (True, False),
        "diffusion": (False, True),
        "discrete": (False, False),
    }
    if representation not in expected_flags:
        problems.append(
            "model.action_representation must be l1, diffusion, or discrete"
        )
    elif (
        bool(model.get("use_l1_regression")),
        bool(model.get("use_diffusion")),
    ) != expected_flags[representation]:
        problems.append(
            f"model flags do not match action_representation={representation!r}: "
            f"expected use_l1_regression={expected_flags[representation][0]} and "
            f"use_diffusion={expected_flags[representation][1]}"
        )
    if representation == "discrete" and data.get("action_space") != "delta":
        problems.append(
            "discrete SO101 RAAG training requires data.action_space='delta'"
        )
    if not model.get("use_proprio"):
        problems.append("model.use_proprio must be true")
    init_from = model.get("init_from")
    if init_from is not None:
        if (
            not isinstance(init_from, dict)
            or not str(init_from.get("run") or "").strip()
            or not isinstance(init_from.get("step"), int)
            or init_from["step"] < 0
        ):
            problems.append(
                "model.init_from must be a mapping {run: <training run id>, step: <int >= 0>}"
            )
    accumulation = int(config["training"].get("gradient_accumulation_steps", 1))
    if accumulation != 1 and oft_root is not None:
        # Accumulation needs the SO101 patch gating saves and validation on the step boundary.
        marker = "is_step_boundary = batch_idx % cfg.grad_accumulation_steps == 0"
        finetune = Path(oft_root) / "vla-scripts/finetune.py"
        if not finetune.is_file() or marker not in finetune.read_text(encoding="utf-8"):
            problems.append(
                f"gradient_accumulation_steps={accumulation} needs the accumulation-boundary "
                "patch in vla-scripts/finetune.py (run "
                "real_robot.openvla_oft.scripts.apply_openvla_oft_so101); without it every "
                "accumulated step writes the checkpoint and reruns validation N times"
            )
    if problems:
        raise ValueError(
            "Invalid SO101 OFT training contract:\n- " + "\n- ".join(problems)
        )


def validate_export_manifest(path: Path, config: dict[str, Any]) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    data = config["data"]
    checks = {
        "image_size": data["image_size"],
        "fps": data["fps"],
        "action_dim": data["action_dim"],
        "proprio_dim": data["proprio_dim"],
    }
    if "action_space" in data:
        checks["action_space"] = data["action_space"]
    if data.get("action_space") == "delta":
        checks["delta_reference"] = DELTA_REFERENCE
        checks["action_chunk_size"] = data["action_chunk_size"]
    errors = [
        f"manifest {key}={manifest.get(key)!r}, expected {value!r}"
        for key, value in checks.items()
        if manifest.get(key) != value
    ]
    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        errors.append("manifest has no exported episodes")
        episodes = []
    splits = {str(item.get("split")) for item in episodes}
    if splits != {"train", "val"}:
        errors.append(f"expected non-empty train and val splits, got {sorted(splits)}")
    required_target = str(data["required_target"])
    wrong_targets = sorted(
        {
            str(item.get("target"))
            for item in episodes
            if item.get("target") != required_target
        }
    )
    if wrong_targets:
        errors.append(
            f"non-training targets found: {wrong_targets}; expected only {required_target}"
        )
    fragment = str(data["required_instruction_fragment"]).lower()
    bad_instructions = [
        int(item.get("episode_index", -1))
        for item in episodes
        if fragment not in str(item.get("instruction", "")).lower()
    ]
    if bad_instructions:
        errors.append(
            f"episodes missing instruction fragment {fragment!r}: {bad_instructions[:10]}"
        )
    duplicate_ids = len({item.get("episode_index") for item in episodes}) != len(
        episodes
    )
    if duplicate_ids:
        errors.append("duplicate episode_index values in export manifest")
    if errors:
        raise ValueError(
            "Export manifest is incompatible with this training run:\n- "
            + "\n- ".join(errors)
        )
    return manifest


def validate_oft_checkout(root: Path) -> None:
    required = [
        root / "vla-scripts/finetune.py",
        root / "vla-scripts/merge_lora_weights_and_save.py",
        root / "prismatic/vla/constants.py",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "OpenVLA-OFT checkout is incomplete: " + ", ".join(missing)
        )
    from .scripts.apply_openvla_oft_so101 import patch_checkout

    patch_checkout(root, check_only=True)


def validate_rlds_directory(
    root: Path, config: dict[str, Any], export_manifest: Path
) -> Path:
    data = config["data"]
    dataset_dir = root / str(data["dataset_name"]) / str(data["dataset_version"])
    info = dataset_dir / "dataset_info.json"
    if not info.is_file():
        raise FileNotFoundError(
            f"Built TFDS dataset not found at {info}. Build RLDS before training."
        )
    value = json.loads(info.read_text(encoding="utf-8"))
    splits = value.get("splits", [])
    if isinstance(splits, dict):
        split_names = set(splits)
    else:
        split_names = {
            str(item.get("name")) for item in splits if isinstance(item, dict)
        }
    if split_names != {"train", "val"}:
        raise ValueError(
            f"TFDS dataset must contain train and val splits, got {sorted(split_names)}"
        )
    built_from = dataset_dir / "source_manifest.json"
    if not built_from.is_file():
        raise FileNotFoundError(
            f"RLDS source manifest is missing: {built_from}. Re-run build_rlds.sh."
        )
    if sha256_file(built_from) != sha256_file(export_manifest):
        raise ValueError("RLDS was built from a different HDF5 export manifest")
    return info


def compute_schedule(
    manifest: dict[str, Any], config: dict[str, Any], num_gpus: int
) -> dict[str, int]:
    data = config["data"]
    training = config["training"]
    chunk = int(data["action_chunk_size"])
    # A delta export stores one [H, D] chunk per frame; an absolute one loses its last H-1 frames.
    prechunked = int(manifest.get("action_chunk_size") or 0) == chunk

    def sample_count(item: dict[str, Any]) -> int:
        frames = int(item["frames"])
        return frames if prechunked else max(0, frames - chunk + 1)

    train_samples = sum(
        sample_count(item)
        for item in manifest["episodes"]
        if item["split"] == "train"
    )
    val_samples = sum(
        sample_count(item)
        for item in manifest["episodes"]
        if item["split"] == "val"
    )
    global_batch = (
        int(training["batch_size_per_gpu"])
        * num_gpus
        * int(training["gradient_accumulation_steps"])
    )
    if train_samples <= 0 or val_samples <= 0:
        raise ValueError(
            f"Not enough chunked samples: train={train_samples}, val={val_samples}"
        )
    steps_per_epoch = math.ceil(train_samples / global_batch)
    max_steps = steps_per_epoch * int(training["target_epochs"])
    decay_step = max(1, round(max_steps * float(training["lr_decay_fraction"])))
    val_freq = max(1, steps_per_epoch * int(training["validation_every_epochs"]))
    save_freq = max(1, steps_per_epoch * int(training["checkpoint_every_epochs"]))
    if max_steps % save_freq:
        raise ValueError(
            "target_epochs must be divisible by checkpoint_every_epochs so the final model is saved"
        )
    return {
        "train_samples": train_samples,
        "val_samples": val_samples,
        "global_batch_size": global_batch,
        "steps_per_epoch": steps_per_epoch,
        "max_steps": max_steps,
        "decay_step": decay_step,
        "val_freq": val_freq,
        "save_freq": save_freq,
    }


def _resolve_base(base_checkpoint: str) -> str:
    """Use the local OPENVLA_7B copy for `openvla/openvla-7b` when it exists, else the hub id."""
    if base_checkpoint != "openvla/openvla-7b":
        return base_checkpoint
    try:
        from raag import paths

        local = Path(paths.path("OPENVLA_7B"))
    except Exception:  # noqa: BLE001 -- no profile for this host; the hub id still works
        return base_checkpoint
    return str(local) if (local / "config.json").is_file() else base_checkpoint


# ---- continued fine-tuning: --resume from another run's checkpoint presented as step 0 ----

INIT_STEP_ALIAS = 0
_STEP_TAGGED = re.compile(r"^(?P<name>.+)--(?P<step>\d+)_checkpoint\.pt$")
# Weights are linked; other files are copied, since finetune.py rewrites them in --vla_path.
_LINKED_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")


def required_init_components(config: dict[str, Any]) -> list[str]:
    """Component files finetune.py loads on resume for this configuration."""
    model = config["model"]
    names = []
    if model.get("use_film"):
        names.append("vision_backbone")
    if model.get("use_proprio"):
        names.append("proprio_projector")
    representation = str(model.get("action_representation", "l1"))
    if representation in ("l1", "diffusion"):
        names.append("action_head")
    if representation == "diffusion":
        names.append("noisy_action_projector")
    return names


def validate_init_source(
    source: Path, step: int, config: dict[str, Any]
) -> dict[str, Path]:
    """Check that `source` is the merged checkpoint the config says to start from."""
    if not (source / "config.json").is_file() or not any(source.glob("model-*.safetensors")):
        raise FileNotFoundError(
            f"{source} is not a merged checkpoint (no config.json / model-*.safetensors). "
            "Training checkpoints keep only the LoRA adapter; merge it first with\n"
            "  python -m real_robot.openvla_oft.materialize_checkpoint --checkpoint <run>--<step>_chkpt\n"
            "and pass the directory it prints."
        )
    declared = config["model"].get("init_from")
    if declared:
        expected_name = f"{declared['run']}--{declared['step']}_chkpt"
        problems = []
        if source.name != expected_name:
            problems.append(f"directory {source.name!r} is not {expected_name!r}")
        if int(step) != int(declared["step"]):
            problems.append(f"--init-step {step} differs from model.init_from.step {declared['step']}")
        if problems:
            raise ValueError(
                "Init checkpoint does not match the config's model.init_from:\n- "
                + "\n- ".join(problems)
            )
    components: dict[str, Path] = {}
    missing = []
    for name in required_init_components(config):
        path = source / f"{name}--{int(step)}_checkpoint.pt"
        if path.is_file():
            components[name] = path
        else:
            missing.append(path.name)
    if missing:
        raise FileNotFoundError(
            f"{source} lacks the component files this config loads: {missing}"
        )
    return components


def init_source_record(
    source: Path, step: int, components: dict[str, Path], workdir: Path, config: dict[str, Any]
) -> dict[str, Any]:
    """What the run was initialised from, for the launch provenance."""
    record: dict[str, Any] = {
        "declared": config["model"].get("init_from"),
        "path": str(source),
        "step": int(step),
        "presented_as_step": INIT_STEP_ALIAS,
        "workdir": str(workdir),
        "components_sha256": {name: sha256_file(path) for name, path in sorted(components.items())},
    }
    sidecar = source / "raag_training.json"
    if sidecar.is_file():
        record["source_raag_training_sha256"] = sha256_file(sidecar)
    return record


def build_init_dir(
    source: Path,
    components: dict[str, Path],
    workdir: Path,
    link: Callable[[Path, Path], None] | None = None,
) -> Path:
    """Present `source` to finetune.py as a step-0 checkpoint in `workdir`.

    Links weights and step-0 component aliases, copies other top-level files, skips subdirectories.
    """
    link = link or (lambda target, path: os.symlink(target, path))
    marker_name = "init_source.json"
    expected = {
        "source": str(source.resolve()),
        "components": {name: str(path.resolve()) for name, path in sorted(components.items())},
    }
    if workdir.exists():
        marker = workdir / marker_name
        if marker.is_file() and json.loads(marker.read_text(encoding="utf-8")) == expected:
            return workdir
        raise FileExistsError(
            f"{workdir} exists and was not built from {source}; remove it or pass another "
            "--init-workdir"
        )
    workdir.mkdir(parents=True)
    for item in sorted(source.iterdir()):
        if not item.is_file() or item.name.startswith("config.json.back."):
            continue
        if _STEP_TAGGED.match(item.name):
            continue
        target = workdir / item.name
        if item.suffix in _LINKED_SUFFIXES:
            link(item.resolve(), target)
        else:
            shutil.copy2(item, target)
    for name, path in sorted(components.items()):
        link(path.resolve(), workdir / f"{name}--{INIT_STEP_ALIAS}_checkpoint.pt")
    (workdir / marker_name).write_text(json.dumps(expected, indent=2), encoding="utf-8")
    return workdir


def base_view(base: str, workdir: Path) -> str:
    """The local base model as a folder of links in ``workdir``, of the same name: finetune.py writes OpenVLA-OFT's model
    code and its own config.json into the folder it trains from, which other policies load. A hub id stays as it is."""
    source = Path(base)
    if not (source / "config.json").is_file():
        return base
    view = workdir / source.resolve().name
    view.mkdir(parents=True, exist_ok=True)
    for item in sorted(source.resolve().iterdir()):
        target = view / item.name
        if not item.is_file() or ".back." in item.name or target.exists():
            continue
        if item.suffix in _LINKED_SUFFIXES:
            target.symlink_to(item)
        else:
            shutil.copy2(item, target)
    return str(view)


def build_command(
    config: dict[str, Any],
    oft_root: Path,
    rlds_root: Path,
    run_root: Path,
    run_id: str,
    num_gpus: int,
    schedule: dict[str, int],
    resume: Path | None = None,
    resume_step: int | None = None,
) -> list[str]:
    data, model, training, logging = (
        config["data"],
        config["model"],
        config["training"],
        config["logging"],
    )
    base = resume if resume is not None else _resolve_base(model["base_checkpoint"])
    command = [
        "torchrun",
        "--standalone",
        "--nnodes",
        "1",
        "--nproc-per-node",
        str(num_gpus),
        str(oft_root / "vla-scripts/finetune.py"),
        "--vla_path",
        str(base),
        "--data_root_dir",
        str(rlds_root),
        "--dataset_name",
        str(data["dataset_name"]),
        "--run_root_dir",
        str(run_root),
        "--seed",
        str(training["seed"]),
        "--use_l1_regression",
        str(bool(model["use_l1_regression"])),
        "--use_diffusion",
        str(bool(model["use_diffusion"])),
        "--use_film",
        str(bool(model["use_film"])),
        "--num_images_in_input",
        str(data["num_images_in_input"]),
        "--use_proprio",
        str(bool(model["use_proprio"])),
        "--batch_size",
        str(training["batch_size_per_gpu"]),
        "--grad_accumulation_steps",
        str(training["gradient_accumulation_steps"]),
        "--learning_rate",
        str(training["learning_rate"]),
        "--lr_warmup_steps",
        str(training["lr_warmup_steps"]),
        "--num_steps_before_decay",
        str(schedule["decay_step"]),
        "--max_steps",
        str(schedule["max_steps"]),
        "--use_val_set",
        "True",
        "--val_freq",
        str(schedule["val_freq"]),
        "--val_time_limit",
        str(training["validation_time_limit_s"]),
        "--save_freq",
        str(schedule["save_freq"]),
        "--save_latest_checkpoint_only",
        str(not bool(training["keep_all_checkpoints"])),
        "--merge_lora_during_training",
        str(bool(training["merge_lora_during_training"])),
        "--image_aug",
        str(bool(training["image_augmentation"])),
        "--shuffle_buffer_size",
        str(training["shuffle_buffer_size"]),
        "--lora_rank",
        str(model["lora_rank"]),
        "--lora_dropout",
        str(model["lora_dropout"]),
        "--wandb_entity",
        str(logging["wandb_entity"]),
        "--wandb_project",
        str(logging["wandb_project"]),
        "--wandb_log_freq",
        str(logging["log_every_steps"]),
        "--run_id_override",
        run_id,
    ]
    if resume is not None:
        if resume_step is None:
            raise ValueError("resume_step is required with resume checkpoint")
        command.extend(["--resume", "True", "--resume_step", str(resume_step)])
    reject_foreign_platform_tokens(command)
    return command


def reject_foreign_platform_tokens(command: list[str]) -> None:
    """Refuse finetune.py arguments containing a token that outranks so101 in OFT's argv sniffing.

    Only finetune.py and its arguments are checked; torchrun's own flags never reach its argv.
    """
    from .deploy.platform_guard import foreign_platform_tokens

    script_index = next(
        (index for index, item in enumerate(command) if item.endswith("finetune.py")),
        None,
    )
    if script_index is None:
        raise ValueError("Training command does not invoke finetune.py")
    command = command[script_index:]
    stolen = foreign_platform_tokens(command)
    if stolen:
        offenders = [
            item for item in command if any(token in item.lower() for token in stolen)
        ]
        raise ValueError(
            "The training command contains embodiment tokens "
            f"{stolen} that outrank 'so101' in OpenVLA-OFT's argv sniffing: {offenders}. "
            "Rename those paths (for example the run root or the RLDS root) so no argument "
            "contains 'libero', 'aloha', or 'bridge'."
        )


def training_environment(config: dict[str, Any], oft_root: Path) -> dict[str, str]:
    """Environment for the child processes, with the patched checkout first on PYTHONPATH."""
    env = os.environ.copy()
    entries = [str(oft_root), str(REPO_ROOT)]
    existing = env.get("PYTHONPATH")
    if existing:
        entries.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(entries)
    env["WANDB_MODE"] = str(config["logging"]["wandb_mode"])
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONHASHSEED"] = str(config["training"]["seed"])
    # TF_DETERMINISTIC_OPS would make TFDS's unseeded shard shuffle raise, so it is unset.
    env.pop("TF_DETERMINISTIC_OPS", None)
    return env


def resolve_init_request(
    args: argparse.Namespace, config: dict[str, Any], run_root: Path, run_id: str
) -> dict[str, Any] | None:
    """Check --init-from against model.init_from (each needs the other); None for a base start."""
    declared = config["model"].get("init_from")
    if args.init_from is None:
        if declared:
            raise ValueError(
                f"{config['experiment']['name']} starts from "
                f"{declared['run']}--{declared['step']}_chkpt (model.init_from); pass "
                "--init-from <merged directory of that checkpoint>"
            )
        if args.init_step is not None or args.init_workdir is not None:
            raise ValueError("--init-step/--init-workdir only apply with --init-from")
        return None
    if not declared:
        raise ValueError(
            "--init-from given, but the config declares no model.init_from; add it to the "
            "config so the run's provenance says what it was initialised from"
        )
    if args.resume is not None or args.resume_step is not None:
        raise ValueError("--init-from (continue on new data) and --resume are exclusive")
    step = int(declared["step"] if args.init_step is None else args.init_step)
    source = args.init_from.resolve()
    components = validate_init_source(source, step, config)
    workdir = (
        args.init_workdir.resolve()
        if args.init_workdir is not None
        else run_root / f"{run_id}.init"
    )
    return {"source": source, "step": step, "components": components, "workdir": workdir}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--openvla-oft-root", type=Path, default=DEFAULT_OFT_ROOT)
    parser.add_argument("--export-manifest", type=Path)
    parser.add_argument("--rlds-root", type=Path)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument(
        "--num-gpus", type=int, default=int(os.environ.get("NUM_GPUS", "1"))
    )
    parser.add_argument("--batch-size-per-gpu", type=int)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run two optimizer steps, validation, and one checkpoint save",
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-step", type=int)
    parser.add_argument(
        "--init-from",
        type=Path,
        help=(
            "Merged checkpoint of ANOTHER run to start this one from (continued fine-tuning "
            "on this config's data); required exactly when the config declares "
            "model.init_from. Unlike --resume, the new run keeps its own step count."
        ),
    )
    parser.add_argument(
        "--init-step",
        type=int,
        help="Step of the --init-from component files (default: model.init_from.step)",
    )
    parser.add_argument(
        "--init-workdir",
        type=Path,
        help="Where the step-0 view of --init-from is built (default: <run-root>/<run-id>.init)",
    )
    parser.add_argument("--code-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_yaml(config_path)
    if args.batch_size_per_gpu is not None:
        if args.batch_size_per_gpu < 1:
            raise ValueError("--batch-size-per-gpu must be positive")
        config["training"]["batch_size_per_gpu"] = args.batch_size_per_gpu
    oft_root = args.openvla_oft_root.resolve()
    validate_training_contract(config, oft_root)
    validate_oft_checkout(oft_root)
    if args.code_only:
        print(
            "Code-only validation passed: SO101 patch and training contract are consistent."
        )
        return
    if args.num_gpus < 1:
        raise ValueError("--num-gpus must be positive")
    for name in ("export_manifest", "rlds_root", "run_root"):
        if getattr(args, name) is None:
            parser.error(
                f"--{name.replace('_', '-')} is required unless --code-only is used"
            )

    export_manifest = args.export_manifest.resolve()
    rlds_root = args.rlds_root.resolve()
    run_root = args.run_root.resolve()
    manifest = validate_export_manifest(export_manifest, config)
    rlds_info = validate_rlds_directory(rlds_root, config, export_manifest)
    env = training_environment(config, oft_root)
    # Check that training imports the patched checkout, then load one RLDS sample through it.
    import_check = [
        sys.executable,
        str(Path(__file__).with_name("verify_so101_oft_import.py")),
        "--openvla-oft-root",
        str(oft_root),
        "--dataset-name",
        str(config["data"]["dataset_name"]),
        "--chunk-size",
        str(config["data"]["action_chunk_size"]),
    ]
    subprocess.run(import_check, check=True, cwd=oft_root, env=env)
    runtime_check = [
        sys.executable,
        str(Path(__file__).with_name("validate_so101_rlds.py")),
        "--openvla-oft-root",
        str(oft_root),
        "--rlds-root",
        str(rlds_root),
        "--dataset-name",
        str(config["data"]["dataset_name"]),
        "--chunk-size",
        str(config["data"]["action_chunk_size"]),
    ]
    subprocess.run(runtime_check, check=True, env=env)
    schedule = compute_schedule(manifest, config, args.num_gpus)
    run_id = args.run_id or str(config["experiment"]["name"])
    if args.smoke:
        schedule.update(
            {"max_steps": 2, "decay_step": 1, "val_freq": 1, "save_freq": 2}
        )
        run_id += "_smoke"
    init = resolve_init_request(args, config, run_root, run_id)
    if init is not None:
        resume, resume_step = init["workdir"], INIT_STEP_ALIAS
    else:
        resume = args.resume.resolve() if args.resume else None
        resume_step = args.resume_step
    command = build_command(
        config,
        oft_root,
        rlds_root,
        run_root,
        run_id,
        args.num_gpus,
        schedule,
        resume,
        resume_step,
    )
    if init is not None:
        print(
            f"Initialised from {init['source']} (step {init['step']}), presented to "
            f"finetune.py as step {INIT_STEP_ALIAS} in {init['workdir']}"
        )

    print(json.dumps(schedule, indent=2))
    print("\nOfficial OpenVLA-OFT command:\n" + shlex.join(command))
    if not args.execute:
        print("\nPreflight passed. Add --execute to start training.")
        return
    if sys.platform == "win32":
        raise RuntimeError(
            "Training execution is supported on a Linux CUDA host, not Windows"
        )
    if subprocess.run(
        [sys.executable, "-c", "import torch; assert torch.cuda.is_available()"],
        check=False,
    ).returncode:
        raise RuntimeError("PyTorch cannot see a CUDA GPU")
    run_root.mkdir(parents=True, exist_ok=True)
    provenance_path = run_root / f"{run_id}.launch.json"
    if provenance_path.exists() and args.resume is None:
        raise FileExistsError(
            f"Refusing to reuse an existing run id: {provenance_path}"
        )
    provenance = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "config_sha256": sha256_file(config_path),
        "export_manifest": str(export_manifest),
        "export_manifest_sha256": sha256_file(export_manifest),
        "rlds_dataset_info_sha256": sha256_file(rlds_info),
        "openvla_oft_source_sha256": _oft_source_fingerprint(oft_root),
        "schedule": schedule,
        "command": command,
        "python": sys.version,
        "pythonpath": env["PYTHONPATH"],
    }
    if init is not None:
        build_init_dir(init["source"], init["components"], init["workdir"])
        provenance["initialized_from"] = init_source_record(
            init["source"], init["step"], init["components"], init["workdir"], config
        )
    elif args.resume is None:
        path = command.index("--vla_path") + 1
        command[path] = base_view(command[path], run_root / f"{run_id}.base")
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    subprocess.run(command, cwd=oft_root, env=env, check=True)


if __name__ == "__main__":
    main()
