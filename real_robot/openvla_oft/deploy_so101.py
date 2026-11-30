"""Validate an SO101 OpenVLA-OFT checkpoint against the evaluation config and launch its server."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from ..remote_access import LOOPBACK_HOSTS, check_bind, server_token
from ..so101 import REPO_ROOT, load_yaml
from .scripts.apply_openvla_oft_so101 import patch_checkout

DEFAULT_CONFIG = REPO_ROOT / "real_robot/configs/evaluation/so101_openvla_oft.yaml"
DEFAULT_OFT_ROOT = REPO_ROOT / "third_party/openvla-oft"


SIDECAR = "raag_training.json"


def training_facts(checkpoint: Path) -> dict:
    """The checkpoint's ``raag_training.json`` (action space, head); absolute / continuous without it."""
    path = checkpoint / SIDECAR
    if not path.is_file():
        return {
            "action_space": "absolute",
            "action_head": "continuous",
            "source": "default",
        }
    facts = json.loads(path.read_text(encoding="utf-8"))
    facts.setdefault("action_space", "absolute")
    facts.setdefault("action_head", "continuous")
    facts["source"] = str(path)
    return facts


def validate_checkpoint(
    checkpoint: Path,
    unnorm_key: str,
    model: dict[str, Any] | None = None,
) -> dict:
    """Require checkpoint head and action semantics to match deployment.

    ``model`` is the evaluation config's model mapping; its head and action representation
    are checked against ``raag_training.json``.
    """
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint}")
    if not (checkpoint / "config.json").is_file():
        if (checkpoint / "lora_adapter").is_dir():
            raise FileNotFoundError(
                f"{checkpoint} is stored adapter-only; build its merged weights with "
                "python -m real_robot.openvla_oft.materialize_checkpoint "
                f"--checkpoint {checkpoint} and serve the directory it prints"
            )
        raise FileNotFoundError(f"Checkpoint is missing config.json: {checkpoint}")
    if not (checkpoint / "dataset_statistics.json").is_file():
        raise FileNotFoundError(f"Checkpoint is missing dataset_statistics.json: {checkpoint}")
    facts = training_facts(checkpoint)
    model_config = model or {}
    expected_action_space = model_config.get("action_space")
    if (
        expected_action_space is not None
        and expected_action_space != facts["action_space"]
    ):
        raise ValueError(
            f"Checkpoint was trained with {facts['action_space']!r} actions but is being "
            f"deployed as {expected_action_space!r}. Sending one as the other is not a degraded "
            f"policy, it is a dangerous one; fix the config."
        )
    expected_delta_reference = model_config.get("delta_reference")
    if expected_action_space == "delta" and (
        expected_delta_reference is None
        or facts.get("delta_reference") != expected_delta_reference
    ):
        raise ValueError(
            "Checkpoint delta reference does not match deployment: "
            f"checkpoint={facts.get('delta_reference')!r}, "
            f"deployment={expected_delta_reference!r}"
        )
    expected_chunk_size = model_config.get("action_chunk_size")
    if expected_action_space == "delta" and (
        expected_chunk_size is None
        or facts.get("action_chunk_size") != expected_chunk_size
    ):
        raise ValueError(
            "Checkpoint action chunk does not match deployment: "
            f"checkpoint={facts.get('action_chunk_size')!r}, "
            f"deployment={expected_chunk_size!r}"
        )
    representation = str(model_config.get("action_representation", ""))
    expected_head = "discrete" if representation == "discrete" else "continuous"
    if representation and facts["action_head"] != expected_head:
        raise ValueError(
            f"Checkpoint sidecar declares {facts['action_head']!r} head but deployment "
            f"requests action_representation={representation!r}"
        )
    required = ["proprio_projector--*checkpoint.pt", "vision_backbone--*checkpoint.pt"]
    if facts["action_head"] == "continuous":
        required.insert(0, "action_head--*checkpoint.pt")
    elif matches := list(checkpoint.glob("action_head--*checkpoint.pt")):
        raise ValueError(
            f"Sidecar says the head is discrete but {len(matches)} action_head file(s) are "
            f"present in {checkpoint}; one of the two is wrong"
        )
    for pattern in required:
        matches = list(checkpoint.glob(pattern))
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one {pattern!r} in {checkpoint}, found {len(matches)}"
            )
    stats = json.loads(
        (checkpoint / "dataset_statistics.json").read_text(encoding="utf-8")
    )
    if unnorm_key not in stats:
        raise KeyError(
            f"Normalization key {unnorm_key!r} is absent from dataset_statistics.json"
        )
    return facts


def build_server_command(
    checkpoint: Path,
    config: dict[str, Any],
    oft_root: Path,
    host: str,
    port: int,
    token_file: Path | None = None,
    sam3_url: str | None = None,
) -> list[str]:
    model = config["model"]
    if str(model.get("action_representation", "l1")) == "discrete":
        token = [] if token_file is None else ["--token-file", str(token_file)]
        sam3 = [] if sam3_url is None else ["--sam3-url", sam3_url]
        return [
            sys.executable,
            "-m",
            "real_robot.openvla_oft.deploy.discrete_server",
            "--checkpoint",
            str(checkpoint),
            "--host",
            host,
            "--port",
            str(port),
            "--unnorm-key",
            str(model["unnorm_key"]),
            "--use-film",
            str(bool(model["use_film"])),
            "--use-proprio",
            str(bool(model["use_proprio"])),
            "--center-crop",
            str(bool(model["center_crop"])),
            "--num-images-in-input",
            str(model["num_images_in_input"]),
            "--lora-rank",
            str(model["lora_rank"]),
            "--export-image-size",
            str(model["export_image_size"]),
            "--openvla-oft-root",
            str(oft_root),
            *token,
            *sam3,
        ]
    # The official continuous-head server has no token check, so it listens on loopback only.
    if host not in LOOPBACK_HOSTS:
        raise SystemExit(
            f"the official L1 server has no authentication; listen on 127.0.0.1, not "
            f"{host!r}, and use an SSH tunnel"
        )
    return [
        sys.executable,
        str(oft_root / "vla-scripts/deploy.py"),
        "--host",
        host,
        "--port",
        str(port),
        "--pretrained_checkpoint",
        str(checkpoint),
        "--use_l1_regression",
        str(bool(model["use_l1_regression"])),
        "--use_diffusion",
        str(bool(model["use_diffusion"])),
        "--use_film",
        str(bool(model["use_film"])),
        "--num_images_in_input",
        str(model["num_images_in_input"]),
        "--use_proprio",
        str(bool(model["use_proprio"])),
        "--center_crop",
        str(bool(model["center_crop"])),
        "--lora_rank",
        str(model["lora_rank"]),
        "--unnorm_key",
        str(model["unnorm_key"]),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--openvla-oft-root", type=Path, default=DEFAULT_OFT_ROOT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8777)
    parser.add_argument(
        "--token-file",
        type=Path,
        help="shared secret the discrete server demands; required off loopback",
    )
    parser.add_argument("--sam3-url", help="the /segment of SAM 3 on this computer, if not on port 8788")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Start the server after preflight",
    )
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    config = load_yaml(args.config.resolve())
    oft_root = args.openvla_oft_root.resolve()
    patch_checkout(oft_root, check_only=True)
    validate_checkpoint(checkpoint, str(config["model"]["unnorm_key"]), config["model"])
    token_file = args.token_file.expanduser().resolve() if args.token_file else None
    check_bind(args.host, server_token(token_file))
    command = build_server_command(
        checkpoint, config, oft_root, args.host, args.port, token_file, args.sam3_url
    )
    print("Server command:")
    print(subprocess.list2cmdline(command))
    if not args.execute:
        print(
            "Preflight passed. Add --execute on the Linux CUDA host to start the server."
        )
        return
    if sys.platform == "win32":
        raise RuntimeError("The verified OpenVLA-OFT server requires a Linux CUDA host")
    representation = str(config["model"].get("action_representation", "l1"))
    cwd = REPO_ROOT if representation == "discrete" else oft_root
    subprocess.run(command, cwd=cwd, check=True)


if __name__ == "__main__":
    main()
