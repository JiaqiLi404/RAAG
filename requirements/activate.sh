# A benchmark's environment, ready to run (docs/RUN.md); source it from the repository root:
#
#   source requirements/activate.sh libero-plus | simpler | maniskill | sam3 | so101
#
# It activates the environment requirements/setup.sh built for the benchmark, puts the repository and third_party/ on
# PYTHONPATH and ffmpeg on PATH. ManiSkill3 and SimplerEnv render with the NVIDIA driver's Vulkan, on the GPU, as our
# numbers did; without that driver they render on the CPU (Mesa's lavapipe), which shifts their success rates.
# LIBERO-Plus gets ImageMagick for its environment wrapper. Set VENV_ROOT as setup.sh had it, if it had one.

_raag_proj="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
_raag_root="${VENV_ROOT:-$_raag_proj}"
_raag_tools="$_raag_root/.tools"
_raag_has_lib() { { ldconfig -p 2> /dev/null || /sbin/ldconfig -p 2> /dev/null; } | grep -q "$1"; }

case "${1:-}" in
  maniskill | so101) _raag_env="$_raag_root/.venv-openvla-oft" ;;
  simpler) _raag_env="$_raag_root/.venv-simplerenv" ;;
  libero-plus) _raag_env="$_raag_root/.venv-openpi" ;;
  sam3) _raag_env="$_raag_tools/mamba/envs/sam3-so101" ;;
  *) _raag_env="" ;;
esac

if [ -z "$_raag_env" ]; then
  echo "usage: source requirements/activate.sh libero-plus | simpler | maniskill | sam3 | so101" >&2
elif [ ! -x "$_raag_env/bin/python" ]; then
  echo "[activate] $_raag_env is missing: bash requirements/setup.sh $1" >&2
else
  if [ -f "$_raag_env/bin/activate" ]; then
    . "$_raag_env/bin/activate"
  else                                                         # SAM 3's conda environment
    export CONDA_PREFIX="$_raag_env" PATH="$_raag_env/bin:$PATH"
  fi
  export PYTHONPATH="$_raag_proj:$_raag_proj/third_party"
  [ -d "$_raag_tools/path" ] && export PATH="$_raag_tools/path:$PATH"

  if [ "$1" = maniskill ] || [ "$1" = simpler ]; then
    # the NVIDIA driver's Vulkan manifest; where the driver is there without one (some containers), SAPIEN's copy
    _raag_icd=""
    for _raag_f in /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json; do
      if [ -f "$_raag_f" ]; then _raag_icd="$_raag_f"; break; fi
    done
    if [ -z "$_raag_icd" ] && nvidia-smi > /dev/null 2>&1 && _raag_has_lib libGLX_nvidia.so.0; then
      _raag_icd="$(ls "$_raag_root"/.venv-openvla-oft/lib/python3*/site-packages/sapien/vulkan_library/nvidia_icd.json \
        2> /dev/null | head -n1)"
    fi
    if [ -n "$_raag_icd" ]; then
      export VK_ICD_FILENAMES="$_raag_icd" VK_DRIVER_FILES="$_raag_icd" RAAG_SIM_BACKEND=gpu RAAG_RENDER_BACKEND=gpu
      echo "[activate] $1: rendering on the GPU (Vulkan: $_raag_icd)"
    else
      _raag_icd="$(ls /usr/share/vulkan/icd.d/lvp_icd*.json 2> /dev/null | head -n1)"
      if [ -n "$_raag_icd" ]; then
        export VK_ICD_FILENAMES="$_raag_icd" VK_DRIVER_FILES="$_raag_icd" RAAG_SIM_BACKEND=gpu RAAG_RENDER_BACKEND=cpu
        echo "[activate] $1: no NVIDIA Vulkan driver, rendering on the CPU (lavapipe); success rates then differ" \
          "from ours, which rendered on the GPU" >&2
      else
        echo "[activate] $1: no Vulkan driver, so no rendering (docs/RUN.md, If something fails)" >&2
      fi
    fi
    if ! _raag_has_lib 'libvulkan.so.1 ' && [ -e "$_raag_tools/vulkan/libvulkan.so.1" ]; then
      export LD_LIBRARY_PATH="$_raag_tools/vulkan${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"   # the Vulkan loader
    fi
  fi
  if [ "$1" = libero-plus ]; then
    export MAGICK_HOME="$_raag_tools/env"                     # ImageMagick, which Wand loads
  fi
  echo "[activate] $1: $_raag_env"
fi
unset _raag_proj _raag_root _raag_tools _raag_env _raag_icd _raag_f
unset -f _raag_has_lib
