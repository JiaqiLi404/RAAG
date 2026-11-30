"""The training of the SO-ARM101's OpenVLA-OFT in one command, on the training computer: the exports of the collection
become anchored deltas and an RLDS dataset, the policy is trained on them, and each checkpoint gets the record of its
training that serving reads. A part whose result is there is skipped; nothing that exists is overwritten.

    python -m real_robot.scripts.train_policy --config so101_oft_disc_delta80 \\
        --exports real_robot/outputs/datasets/so101_raag_hdf5 real_robot/outputs/datasets/so101_raag_hdf5_phase2

``--smoke`` trains two steps, with a validation and a save; ``--dry-run`` prints the commands and runs nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from raag import paths

from ..openvla_oft.materialize_checkpoint import is_materialized, materialize
from ..so101 import REPO_ROOT, load_yaml, sha256_file

CONFIGS = REPO_ROOT / "real_robot/configs/training"
DATASETS = REPO_ROOT / "real_robot/outputs/datasets"


class Runner:
    """Runs a command from the repository's root; ``dry`` only prints it."""

    def __init__(self, dry: bool):
        self.dry = dry

    def module(self, name: str, *args) -> None:
        self.run([sys.executable, "-m", f"real_robot.openvla_oft.{name}", *map(str, args)])

    def run(self, command: list[str], env: dict[str, str] | None = None) -> None:
        words = ["python" if word == sys.executable else word for word in command]
        shown = " ".join([f"{key}={value}" for key, value in (env or {}).items()] + words)
        print(f"  {shown}", flush=True)
        if not self.dry:
            code = subprocess.run(command, cwd=REPO_ROOT, env={**os.environ, **(env or {})}, check=False).returncode
            if code:
                raise SystemExit(f"stopped (exit code {code}): {shown}")


def part(title: str) -> None:
    print(f"\n== {title}", flush=True)


def config_path(name: str) -> Path:
    path = Path(name) if name.endswith(".yaml") else CONFIGS / f"{name}.yaml"
    if not path.is_file():
        raise SystemExit(f"no training config {name}: {', '.join(sorted(p.stem for p in CONFIGS.glob('*.yaml')))}, or a "
                         "file of your own")
    return path.resolve()


def manifest_of(export: Path) -> dict:
    path = export / "manifest.json"
    if not path.is_file():
        raise SystemExit(f"{export} is not an export of a collection: it has no manifest.json")
    return json.loads(path.read_text(encoding="utf-8"))


def anchored_deltas(run: Runner, exports: list[Path], dest: Path) -> Path:
    """The exports as one anchored-delta export: merged into ``dest``, or, if it already is one, the export itself."""
    part("anchored deltas")
    spaces = [manifest_of(export).get("action_space", "absolute") for export in exports]
    if spaces == ["delta"]:
        print(f"  there: {exports[0]}")
        return exports[0]
    if "delta" in spaces:
        raise SystemExit("an anchored-delta export is trained on alone: give the exports that it was made from instead")
    if (dest / "manifest.json").is_file():
        made_from = manifest_of(dest)
        now = [sha256_file(export / "manifest.json") for export in exports]
        if made_from.get("source_manifests_sha256", now) != now or (
                [Path(source).name for source in made_from["sources"]] != [export.name for export in exports]):
            raise SystemExit(f"{dest} was made from other exports ({made_from['sources']}): give another folder with --delta")
        print(f"  there: {dest}")
        return dest
    # into a .part folder that gets its name once it is complete; one that is there is of an interrupted merge
    part_folder = dest.with_name(dest.name + ".part")
    sources = [word for export in exports for word in ("--source", export)]
    run.module("merge_so101_exports", *sources, "--dest", part_folder, "--action-space", "delta",
               *(["--force"] if part_folder.exists() else []))
    if not run.dry:
        part_folder.rename(dest)
    return dest


def rlds_dataset(run: Runner, config: dict, delta: Path, root: Path) -> None:
    """The RLDS dataset that OpenVLA-OFT's training reads, built from the anchored deltas."""
    part("RLDS dataset")
    data = config["data"]
    made_from = root / str(data["dataset_name"]) / str(data["dataset_version"]) / "source_manifest.json"
    if not made_from.is_file():
        run.run(["bash", "real_robot/openvla_oft/build_rlds.sh"],
                {"SO101_RAAG_HDF5_ROOT": str(delta), "RLDS_ROOT": str(root)})
    elif (delta / "manifest.json").is_file() and sha256_file(made_from) != sha256_file(delta / "manifest.json"):
        raise SystemExit(f"{root} was built from another export: give another folder with --rlds")
    else:
        print(f"  there: {root}")


def start_checkpoint(run: Runner, config: dict, given: str | None) -> list[str]:
    """train.py's --init-from for a config that starts from another run's checkpoint: that checkpoint, merged."""
    declared = config["model"].get("init_from")
    if not declared:
        return []
    part("checkpoint to start from")
    name = f"{declared['run']}--{declared['step']}_chkpt"
    checkpoint = Path(given or Path(paths.path("SO101_WEIGHTS")) / name)
    if run.dry or is_materialized(checkpoint):
        print(f"  {checkpoint}")
        return ["--init-from", str(checkpoint)]
    return ["--init-from", str(materialize(checkpoint))]


def step_of(checkpoint: Path) -> int:
    return int(re.search(r"--(\d+)_chkpt$", checkpoint.name).group(1))


def train(args: argparse.Namespace, run: Runner) -> list[Path]:
    path = config_path(args.config)
    config = load_yaml(path)
    exports = [Path(export).resolve() for export in args.exports]
    delta = anchored_deltas(run, exports, Path(args.delta or DATASETS / f"{path.stem}_delta").resolve())
    rlds = Path(args.rlds or DATASETS / f"{path.stem}_rlds").resolve()
    rlds_dataset(run, config, delta, rlds)
    shown = path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else path
    runs = Path(args.runs or paths.path("SO101_WEIGHTS")).resolve()
    name = str(config["experiment"]["name"]) + ("_smoke" if args.smoke else "")

    launched = runs / f"{name}.launch.json"
    others = [] if launched.is_file() else sorted(runs.glob(f"{name}--*_chkpt"))
    if others:
        raise SystemExit(f"{runs} has checkpoints of another training of this name ({others[0].name}): give the run a "
                         "folder of its own with --runs")
    init = [] if launched.is_file() else start_checkpoint(run, config, args.init_from)
    part("training")
    if launched.is_file():
        print(f"  there: {launched}")
    else:
        run.module("train", "--config", shown, "--export-manifest", delta / "manifest.json", "--rlds-root", rlds,
                   "--run-root", runs, "--num-gpus", args.num_gpus, *init, *(["--smoke"] if args.smoke else []), "--execute")

    part("the checkpoints' record of the training")
    checkpoints = sorted(runs.glob(f"{name}--*_chkpt"), key=step_of)
    if run.dry and not checkpoints:
        checkpoints = [runs / f"{name}--<step>_chkpt"]
    elif not run.dry:
        last = int(json.loads(launched.read_text(encoding="utf-8"))["schedule"]["max_steps"])
        if not checkpoints or step_of(checkpoints[-1]) < last:
            there = ", ".join(str(step_of(checkpoint)) for checkpoint in checkpoints) or "none"
            raise SystemExit(f"The training was stopped before its last step, {last} (checkpoints: {there}). Move "
                             f"{launched} and the checkpoints away and run the same command again.")
    run.module("write_training_sidecar", "--config", shown, "--manifest", delta / "manifest.json",
               *[word for checkpoint in checkpoints for word in ("--checkpoint", checkpoint)])
    print("\nCheckpoints, the last one is the one to use:", *checkpoints, sep="\n  ")
    return checkpoints


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="a training config of real_robot/configs/training, or a file")
    p.add_argument("--exports", required=True, nargs="+",
                   help="the exports of the collection (export_lerobot_hdf5), or one anchored-delta export")
    p.add_argument("--delta", help="the anchored deltas (default real_robot/outputs/datasets/<config>_delta)")
    p.add_argument("--rlds", help="the RLDS dataset (default real_robot/outputs/datasets/<config>_rlds)")
    p.add_argument("--runs", help="the checkpoints (default real_robot/outputs/weights, the path key SO101_WEIGHTS)")
    p.add_argument("--init-from", help="the checkpoint that the config starts from (default: the one it names, under the "
                                       "path key SO101_WEIGHTS)")
    p.add_argument("--num-gpus", type=int, default=1)
    p.add_argument("--smoke", action="store_true", help="two steps, a validation and a save")
    p.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    return p


def main() -> None:
    args = parser().parse_args()
    train(args, Runner(args.dry_run))


if __name__ == "__main__":
    main()
