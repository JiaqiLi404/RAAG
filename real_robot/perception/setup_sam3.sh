#!/usr/bin/env bash
set -euo pipefail

# SAM3 gets its own env: OpenVLA-OFT pins the transformers 4.40.1 fork, SAM3 Video needs 5.x.
ENV_NAME="${SAM3_CONDA_ENV:-sam3-so101}"
REVISION="3c879f39826c281e95690f02c7821c4de09afae7"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_DIR="${RAAG_SAM3:-${REPO_ROOT}/real_robot/outputs/weights/sam3/${REVISION}}"
cd "${REPO_ROOT}"

# conda, or the micromamba requirements/setup.sh passes as RAAG_CONDA
CONDA="${RAAG_CONDA:-conda}"
if [ "${CONDA}" = conda ] && ! command -v conda >/dev/null 2>&1; then
  source "${HOME}/miniforge3/etc/profile.d/conda.sh"
fi

if ! "${CONDA}" env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  "${CONDA}" create -y -n "${ENV_NAME}" -c conda-forge python=3.10 pip
fi

"${CONDA}" run -n "${ENV_NAME}" python -m pip install \
  --index-url https://download.pytorch.org/whl/cu124 \
  torch==2.4.1 torchvision==0.19.1
"${CONDA}" run -n "${ENV_NAME}" python -m pip install \
  transformers==5.3.0 kernels==0.10.2 accelerate==1.10.1 av opencv-python-headless \
  scipy pyyaml pandas==2.2.3 pyarrow huggingface-hub pytest

if [[ "${SAM3_ENV_ONLY:-0}" = 1 ]]; then   # requirements/setup.sh: the weights are requirements/download.sh's
  echo "SAM 3's environment is ready: ${ENV_NAME}"
  exit 0
fi

if [[ ! -s "${MODEL_DIR}/config.json" || ! -s "${MODEL_DIR}/model.safetensors" ]]; then
  if ! "${CONDA}" run -n "${ENV_NAME}" python -c \
    'from huggingface_hub import get_token; raise SystemExit(0 if get_token() else 1)'; then
    echo "facebook/sam3 is gated and this user is not logged in to Hugging Face." >&2
    echo "Request access at https://huggingface.co/facebook/sam3, then log in:" >&2
    echo "  bash requirements/download.sh login    (or: ${CONDA} run -n ${ENV_NAME} hf auth login)" >&2
    exit 2
  fi
  mkdir -p "${MODEL_DIR}"
  "${CONDA}" run -n "${ENV_NAME}" hf download facebook/sam3 \
    --revision "${REVISION}" --local-dir "${MODEL_DIR}"
else
  echo "Using complete local SAM3 snapshot: ${MODEL_DIR}"
fi

RAAG_SAM3="${MODEL_DIR}" "${CONDA}" run -n "${ENV_NAME}" python -c \
  'from real_robot.perception.sam3_tracker import Sam3TrackerConfig; from transformers import Sam3VideoModel, Sam3VideoProcessor; print(Sam3TrackerConfig().resolve())'

echo "SAM3 ready: ${MODEL_DIR}"
