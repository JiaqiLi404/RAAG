"""Rebuild the merged weights of an adapter-only SO101 checkpoint with upstream's merge script.

The base is the local openvla-7b copy or, for a run trained with ``train.py --init-from``, the
merged checkpoint that its ``raag_training.json`` names (``initialized_from``). The merge goes
into the ``SO101_MERGED`` cache, never into the source directory, and keeps the sidecar.

    python -m real_robot.openvla_oft.materialize_checkpoint --checkpoint <dir>
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from raag import paths

from ..so101 import REPO_ROOT, sha256_file

DEFAULT_OFT_ROOT = REPO_ROOT / "third_party/openvla-oft"
SIDECAR = "raag_training.json"
# What a merge needs besides the base model.
REQUIRED_SOURCES = ("lora_adapter/adapter_model.safetensors",
                    "lora_adapter/adapter_config.json",
                    "dataset_statistics.json")
REQUIRED_GLOBS = ("vision_backbone--*.pt", "proprio_projector--*.pt")


def missing_sources(checkpoint: Path) -> list[str]:
    """The merge inputs absent from `checkpoint`; a continuous head also needs its action head."""
    absent = [name for name in REQUIRED_SOURCES if not (checkpoint / name).is_file()]
    absent += [pattern for pattern in REQUIRED_GLOBS if not list(checkpoint.glob(pattern))]
    facts = checkpoint / SIDECAR
    if not facts.is_file():
        absent.append(SIDECAR)
    else:
        head = json.loads(facts.read_text(encoding="utf-8")).get("action_head")
        if head == "continuous" and not list(checkpoint.glob("action_head--*.pt")):
            absent.append("action_head--*.pt (the sidecar says this is a continuous head)")
    return absent


def is_materialized(checkpoint: Path) -> bool:
    """A checkpoint is loadable when the merge products are present, all of them, not just the sources."""
    if not (checkpoint / "config.json").is_file():
        return False
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        return all((checkpoint / shard).is_file() for shard in shards)
    return any(checkpoint.glob("model-*.safetensors"))


def same_adapter(checkpoint: Path, merged: Path) -> bool:
    """`merged`, which keeps the sources it was made from, was made from this checkpoint."""
    ours, theirs = (folder / REQUIRED_SOURCES[0] for folder in (checkpoint, merged))
    return not theirs.is_file() or (
        ours.stat().st_size == theirs.stat().st_size and sha256_file(ours) == sha256_file(theirs)
    )


def merged_location(checkpoint: Path, merged_root: Path | None = None) -> Path:
    """Directory of the merged form: `<merged_root or SO101_MERGED>/<checkpoint name>`."""
    root = Path(merged_root) if merged_root is not None else Path(paths.path("SO101_MERGED"))
    return root / checkpoint.name


def init_source(checkpoint: Path) -> Path | None:
    """The sibling checkpoint the sidecar's initialized_from names, or None for openvla-7b."""
    sidecar = checkpoint / SIDECAR
    try:
        declared = json.loads(sidecar.read_text(encoding="utf-8")).get("initialized_from")
    except (OSError, ValueError):
        declared = None
    if not declared:
        return None
    source = checkpoint.parent / f"{declared['run']}--{int(declared['step'])}_chkpt"
    if not source.is_dir():
        raise SystemExit(
            f"{checkpoint.name} was fine-tuned on the merged weights of {source.name}, which "
            f"are its base, but {source} does not exist; put that checkpoint next to it"
        )
    return source


def recorded_base(checkpoint: Path) -> str | None:
    """The base model the adapter was trained against, as PEFT recorded it."""
    try:
        config = json.loads(
            (checkpoint / "lora_adapter" / "adapter_config.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
    return config.get("base_model_name_or_path") or None


def materialize(
    checkpoint: Path,
    base: Path | None = None,
    oft_root: Path | None = None,
    force: bool = False,
    merged_root: Path | None = None,
) -> Path:
    """Rebuild `checkpoint`'s merged weights into the cache root and return that directory."""
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint}")
    if is_materialized(checkpoint):
        print(f"[materialize] already merged in place: {checkpoint}")
        return checkpoint

    destination = merged_location(checkpoint, merged_root)
    absent = missing_sources(checkpoint)
    if is_materialized(destination) and not force:
        if absent or same_adapter(checkpoint, destination):
            print(f"[materialize] cache hit: {destination}")
            return destination
        print(f"[materialize] {destination} was merged from another checkpoint of this name: merging this one")
    if absent:
        raise SystemExit(
            "cannot materialize: the sources this needs are missing.\n  missing: "
            + "\n  missing: ".join(absent)
        )

    oft_root = (Path(oft_root) if oft_root is not None else DEFAULT_OFT_ROOT).resolve()
    init = init_source(checkpoint) if base is None else None
    if init is not None:
        # Its own init chain, if any, is followed the same way; a cache hit is reused.
        print(f"[materialize] {checkpoint.name} was fine-tuned from {init.name}; merging onto it")
        base = materialize(init, None, oft_root, False, merged_root)
    elif base is None:
        base = Path(paths.path("OPENVLA_7B"))
        recorded = recorded_base(checkpoint)
        if recorded is not None and Path(recorded).name != base.name:
            raise SystemExit(
                f"{checkpoint.name}'s adapter was trained on {recorded}, not on {base.name}, "
                "and its raag_training.json does not say which checkpoint that was "
                "(initialized_from). Rewrite the sidecar with write_training_sidecar from the "
                "run's training config, or pass --base."
            )
    # Resolve before the merge runs with cwd=oft_root, where a relative --base would not resolve.
    base = Path(base).resolve()
    if not base.is_dir():
        raise FileNotFoundError(
            f"Base model not found: {base}. Set RAAG_OPENVLA_7B or pass --base."
        )

    # Upstream merges in place, so the sources are copied to the cache and merged there, in a .part folder that gets its
    # name once it is complete.
    part = destination.with_name(destination.name + ".part")
    if part.exists():
        shutil.rmtree(part)
    part.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(checkpoint, part)
    print(f"[materialize] staged sources into {part}")

    preserved = part / SIDECAR
    with tempfile.TemporaryDirectory() as scratch:
        backup = Path(scratch) / SIDECAR
        if preserved.is_file():
            shutil.copyfile(preserved, backup)

        command = [
            sys.executable,
            str(oft_root / "vla-scripts/merge_lora_weights_and_save.py"),
            "--base_checkpoint", str(base),
            "--lora_finetuned_checkpoint_dir", str(part),
        ]
        print("[materialize] " + subprocess.list2cmdline(command))
        subprocess.run(command, cwd=oft_root, check=True)

        if backup.is_file() and not preserved.is_file():
            shutil.copyfile(backup, preserved)
            print("[materialize] restored the sidecar the merge overwrote")

    if not is_materialized(part):
        raise RuntimeError(
            f"merge reported success but {part} still has no config.json/model shards"
        )
    if destination.exists():
        shutil.rmtree(destination)
    part.rename(destination)
    print(f"[materialize] {destination} is deployable")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--base", type=Path, help="defaults to the OPENVLA_7B path key")
    parser.add_argument("--openvla-oft-root", type=Path, default=DEFAULT_OFT_ROOT)
    parser.add_argument("--merged-root", type=Path,
                        help="cache root; defaults to the SO101_MERGED path key")
    parser.add_argument("--force", action="store_true", help="re-merge even if cached")
    args = parser.parse_args()
    print(materialize(args.checkpoint, args.base, args.openvla_oft_root,
                      args.force, args.merged_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
