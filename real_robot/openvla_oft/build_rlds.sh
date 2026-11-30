#!/usr/bin/env bash
set -euo pipefail

: "${SO101_RAAG_HDF5_ROOT:?Set SO101_RAAG_HDF5_ROOT to the exported HDF5 directory}"
: "${RLDS_ROOT:?Set RLDS_ROOT to the output parent for the built TFDS dataset}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

test -f "${SO101_RAAG_HDF5_ROOT}/manifest.json"
mkdir -p "${RLDS_ROOT}"

# Calls builder.download_and_prepare() directly; the `tfds build` CLI would import apache_beam.
python -m real_robot.openvla_oft.build_so101_rlds --data-dir "${RLDS_ROOT}"

DATASET_DIR="${RLDS_ROOT}/so101_raag_pick_place/2.0.0"
test -f "${DATASET_DIR}/dataset_info.json"
cp "${SO101_RAAG_HDF5_ROOT}/manifest.json" "${DATASET_DIR}/source_manifest.json"

python "${SCRIPT_DIR}/validate_so101_rlds.py" \
  --openvla-oft-root "${OPENVLA_OFT_ROOT:-${REPO_ROOT}/third_party/openvla-oft}" \
  --rlds-root "${RLDS_ROOT}"
