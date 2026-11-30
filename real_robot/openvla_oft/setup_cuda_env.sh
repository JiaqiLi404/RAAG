#!/usr/bin/env bash
set -euo pipefail

# Run after: conda create -n openvla-oft-so101 python=3.10 -y
#            conda activate openvla-oft-so101

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OFT_ROOT="${REPO_ROOT}/third_party/openvla-oft"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

python -m real_robot.openvla_oft.scripts.apply_openvla_oft_so101 \
  --openvla-oft "${OFT_ROOT}"
python -m real_robot.openvla_oft.scripts.apply_openvla_oft_so101 \
  --openvla-oft "${OFT_ROOT}" --check

python -m pip install --upgrade pip setuptools wheel
python -m pip install -e "${OFT_ROOT}"
# The fork reports stock Transformers' version, so force-reinstall the pinned commit last.
python -m pip install --force-reinstall --no-deps \
  "git+https://github.com/moojink/transformers-openvla-oft.git@bc339d9ad707454c0c115970db43c260067c61ab"
python -m pip install packaging ninja h5py "opencv-python-headless==4.10.0.84"
# tensorflow-metadata 1.17.2 pins protobuf 4, which both TensorFlow 2.15/TFDS (<5) and W&B accept.
python -m pip install "tensorflow-metadata==1.17.2"
python -m pip install "flash-attn==2.5.5" --no-build-isolation

python "${SCRIPT_DIR}/verify_cuda_environment.py"
