"""Fail fast when the CUDA host does not match the verified OFT environment."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import sys

TRANSFORMERS_COMMIT = "bc339d9ad707454c0c115970db43c260067c61ab"


def main() -> None:
    # Upstream asks for Python 3.10; any >= 3.10 passes, the transformers fork pin is the real check.
    if sys.version_info[:2] < (3, 10):
        raise RuntimeError(f"The official OFT stack needs Python >= 3.10, got {sys.version}")
    import tensorflow as tf
    import tensorflow_datasets as tfds
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot see CUDA")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("OpenVLA-OFT training requires a GPU with bfloat16 support")
    direct_url = importlib.metadata.distribution("transformers").read_text("direct_url.json") or ""
    if TRANSFORMERS_COMMIT not in direct_url:
        raise RuntimeError(
            "Transformers is not the pinned moojink fork. Re-run setup_cuda_env.sh; "
            "stock transformers can silently change OFT numerics."
        )
    report = {
        "status": "pass",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_count": torch.cuda.device_count(),
        "bf16": torch.cuda.is_bf16_supported(),
        "transformers": transformers.__version__,
        "tensorflow": tf.__version__,
        "tensorflow_datasets": tfds.__version__,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
