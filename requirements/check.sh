#!/bin/bash
# Checks the installation (docs/DATA.md): every environment present (its packages, the GPU, the simulator's rendering),
# the files (download.sh list), and the tests.
#
#   bash requirements/check.sh
SCRIPT=check
# shellcheck source=requirements/common.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

# gpu_check PYTHON: a matrix product on the GPU, where one is visible
gpu_check() {
  nvidia-smi > /dev/null 2>&1 || return 0
  "$1" -c "import torch
x = torch.randn(256, 256, device='cuda')
torch.cuda.synchronize(); float((x @ x).sum())
print('GPU OK:', torch.cuda.get_device_name(), 'torch', torch.__version__)"
}

check() {
  local ok=1
  export PYTHONPATH="$PROJ:$TP"
  if [ -x "$OFT_VENV/bin/python" ]; then
    stage "check: the OpenVLA-OFT venv"
    local ms_code
    ms_code="$(dir_of RL4VLA_MS third_party/RL4VLA/ManiSkill)"
    PYTHONPATH="$ms_code:$PYTHONPATH" "$OFT_VENV/bin/python" - "$ms_code" << 'EOF' || ok=0
import importlib.metadata as m, json, os, sys
url = json.loads(m.distribution("transformers").read_text("direct_url.json") or "{}").get("url", "")
assert "moojink" in url, f"transformers is not moojink's fork ({url!r}): the OFT forward would be wrong"
import mani_skill, rlinf.models, raag
home = os.path.realpath(sys.argv[1])
assert os.path.realpath(mani_skill.__file__).startswith(home), f"mani_skill is not RL4VLA's: {mani_skill.__file__}"
import inspect
from rlinf.models.embodiment.openvla_oft.rlinf import openvla_oft_action_model as oft
assert "logit_bias" in inspect.getsource(oft), "RLinf without this repository's patch (requirements/patches)"
print("OFT venv OK:", m.version("torch"), "transformers fork, RL4VLA ManiSkill, patched RLinf")
EOF
    gpu_check "$OFT_VENV/bin/python" || ok=0
    # a SAPIEN render system on the Vulkan driver requirements/activate.sh picks, where ManiSkill3 is set up (the venv
    # is LIBERO-Plus's too)
    if [ -e "${MS_ASSET_DIR:-$HOME/.maniskill}/$MS_WIDOWX" ]; then
      (
        set +eu
        # shellcheck source=/dev/null
        . "$REQ/activate.sh" maniskill
        python -c "import sapien; sapien.render.RenderSystem(); print('ManiSkill3 renders')"
      ) || { note "ManiSkill3 cannot render: docs/RUN.md, If something fails"; ok=0; }
    fi
  fi
  if [ -x "$OPENPI_VENV/bin/python" ]; then
    stage "check: the openpi venv and LIBERO-Plus's side folders"
    PYTHONPATH="$TP/pyoverlay_mujoco332:$TP/pyoverlay_plus:$PYTHONPATH" JAX_PLATFORMS=cpu \
      MAGICK_HOME="$TOOLS/env" "$OPENPI_VENV/bin/python" - << 'EOF' || ok=0
import importlib.metadata as m
assert m.version("transformers") == "4.54.1", m.version("transformers")
import mujoco, openpi, openpi_client
assert mujoco.__version__ == "3.3.2", f"MuJoCo {mujoco.__version__}: third_party/pyoverlay_mujoco332 not first"
import wand.image  # loads ImageMagick's library
import skimage
print("openpi venv OK:", m.version("torch"), "transformers 4.54.1, MuJoCo 3.3.2, Wand with ImageMagick")
EOF
    if [ -d "$TP/pyoverlay_openpi_torch" ]; then
      PYTHONPATH="$TP/pyoverlay_openpi_torch:$TP/openpi_clean/src" "$OPENPI_VENV/bin/python" - << 'EOF' || ok=0
import transformers, inspect
from transformers.models.gemma import modeling_gemma
assert transformers.__version__ == "4.53.2", transformers.__version__
assert "adarms" in inspect.getsource(modeling_gemma).lower(), "openpi's transformers_replace is not in the side folder"
print("openpi PyTorch side folder OK: transformers 4.53.2 with openpi's replacements")
EOF
    fi
    gpu_check "$OPENPI_VENV/bin/python" || ok=0
    if nvidia-smi > /dev/null 2>&1; then
      MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH="$TP/pyoverlay_mujoco332" \
        "$OPENPI_VENV/bin/python" -c "import mujoco
ctx = mujoco.GLContext(64, 64); ctx.make_current(); ctx.free(); print('MuJoCo renders through EGL')" \
        || { note "MuJoCo cannot render through EGL: docs/RUN.md, If something fails"; ok=0; }
    fi
  fi
  if [ -x "$SIMPLER_VENV/bin/python" ]; then
    stage "check: the SimplerEnv venv"
    "$SIMPLER_VENV/bin/python" - << 'EOF' || ok=0
import importlib.metadata as m
import simpler_env, mani_skill2_real2sim, sapien
assert m.version("sapien") == "2.2.2" and m.version("transformers") == "4.47.1"
print("SimplerEnv venv OK:", m.version("torch"), "sapien 2.2.2, transformers 4.47.1")
EOF
    gpu_check "$SIMPLER_VENV/bin/python" || ok=0
    (
      set +eu
      # shellcheck source=/dev/null
      . "$REQ/activate.sh" simpler
      python -c "import os, simpler_env
simpler_env.make('widowx_carrot_on_plate').reset()      # SAPIEN 2's renderer alone does not fail without a driver
print('SimplerEnv renders', flush=True); os._exit(0)"
    ) || { note "SimplerEnv cannot render: docs/RUN.md, If something fails"; ok=0; }
  fi
  bash "$REQ/download.sh" list
  local py
  for py in "$OFT_VENV/bin/python" "$OPENPI_VENV/bin/python"; do
    if [ -x "$py" ]; then
      stage "tests ($py)"
      # (the two that hold raag/paths.py as released, which a reader may edit, are left out)
      (cd "$PROJ" && "$py" -m pytest -q tests -k "not default_profile and not the_downloads_and_the_docs") || ok=0
      break
    fi
  done
  [ "$ok" = 1 ] && note "all checks passed" || die "a check failed (above)"
}

case "${1:-}" in
  -h | --help) usage; exit 0 ;;
esac
cd "$PROJ"
load_paths
check
