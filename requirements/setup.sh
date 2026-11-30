#!/bin/bash
# RAAG's environments, one command per benchmark (docs/INSTALL.md): the third-party code, into third_party/ at the
# commits our numbers were run with (with this repository's patches), and the Python environments, at the repository's
# root. Needs Linux x86_64 with an NVIDIA driver, git and curl (or wget); no root. Its tools go into .tools/:
# micromamba, and from conda-forge uv, ffmpeg, ImageMagick, CMake, make and, where the system has none, a compiler.
# VENV_ROOT=<dir> puts the environments and .tools/ elsewhere. A rerun resumes. Models, datasets and memories:
# download.sh.
#
#   bash requirements/setup.sh libero-plus     LIBERO-Plus: pi0, pi0.5 and OpenVLA-OFT
#   bash requirements/setup.sh simpler         SimplerEnv Bridge: OpenVLA-7B and SpatialVLA
#   bash requirements/setup.sh maniskill       FailureBench and ManiSkill3
#   bash requirements/setup.sh all             the three benchmarks
#   bash requirements/setup.sh sam3            optional: SAM 3, for predicted object masks
#   bash requirements/setup.sh so101           the SO-ARM101 (docs/REAL_ROBOT.md): training and serving its policy, SAM 3
#
# torch's CUDA build follows the driver: CUDA 12.8, the build our numbers ran with, where the driver supports it, else
# CUDA 12.6. RAAG_CUDA=cu126|cu128 decides instead; without a visible GPU it is 12.8.
SCRIPT=setup
# shellcheck source=requirements/common.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

# micromamba, pinned and checked; it installs the other tools from conda-forge (uv at the version the environments were
# built with)
MICROMAMBA_URL=https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-0/micromamba-linux-64
MICROMAMBA_SHA256=701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd
TOOLS_SPEC="uv=0.11.20 ffmpeg=7 imagemagick=7.1 cmake=3.31 make libvulkan-loader"
COMPILERS_SPEC="gcc=13 gxx=13"
# what the SO-ARM101's policy server needs beside the OpenVLA-OFT venv
SERVER_SPEC="fastapi==0.136.1 starlette==1.0.0 uvicorn==0.47.0"

# ver_ge A B: version A is B or later
ver_ge() { [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -n1)" = "$2" ]; }

# get URL FILE: download URL into FILE
get() {
  if command -v curl > /dev/null; then curl -fsSL --retry 3 -o "$2" "$1"; else wget -q -O "$2" "$1"; fi
}

# ---- preparation: the machine, torch's CUDA build, the tools -------------------------------------------------------

prepare() {
  [ "$(uname -s)/$(uname -m)" = Linux/x86_64 ] || die "RAAG's environments need Linux on x86_64"
  command -v git > /dev/null || die "git is needed"
  command -v python3 > /dev/null || die "python3 is needed"                # common.sh reads raag/paths.py with it
  command -v curl > /dev/null || command -v wget > /dev/null || die "curl or wget is needed"
  pick_cuda
  tools
}

# CUDA: torch's CUDA build, cu128 where the driver supports CUDA 12.8 and the GPU is a Volta or newer, else cu126
pick_cuda() {
  CUDA="${RAAG_CUDA:-}"
  if [ -z "$CUDA" ]; then
    CUDA=cu128
    if nvidia-smi > /dev/null 2>&1; then
      local drv cap gpu
      # "CUDA Version: 12.8" in nvidia-smi's header ("CUDA UMD Version" in newer drivers)
      drv="$(nvidia-smi | grep -oE 'CUDA[A-Za-z ]* Version: *[0-9]+\.[0-9]+' | grep -oE '[0-9.]+$' | head -n1 || true)"
      cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2> /dev/null | sort -V | head -n1 || true)"
      gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2> /dev/null | head -n1 || true)"
      if [ -n "$drv" ] && ! ver_ge "$drv" 12.0; then
        die "the NVIDIA driver supports CUDA $drv; RAAG needs CUDA 12 (driver 525 or newer, 570 or newer for CUDA 12.8)"
      fi
      if { [ -n "$drv" ] && ! ver_ge "$drv" 12.8; } || { [ -n "$cap" ] && ! ver_ge "$cap" 7.0; }; then
        CUDA=cu126
      fi
      note "GPU: ${gpu:-?} (compute capability ${cap:-?}), driver for CUDA ${drv:-?}: torch's $CUDA build"
    else
      note "no GPU visible: torch's cu128 build; RAAG_CUDA=cu126 for a driver older than 570"
    fi
  fi
  case "$CUDA" in cu126 | cu128) ;; *) die "RAAG_CUDA=$CUDA: cu126 or cu128" ;; esac
  TORCH_INDEX="https://download.pytorch.org/whl/$CUDA"
  [ "$CUDA" = cu128 ] || note "our numbers ran with the cu128 build; with $CUDA they may differ slightly"
}

# micromamba from its release (pinned, checksum checked) into .tools/bin, with a package cache of its own (.tools/mamba)
# and no configuration file: a conda's or mamba's caches, which `clean` would empty too, are not its business
mm() {
  local bin="$TOOLS/bin/micromamba"
  if [ ! -x "$bin" ]; then
    mkdir -p "$TOOLS/bin"
    get "$MICROMAMBA_URL" "$bin.part"
    echo "$MICROMAMBA_SHA256  $bin.part" | sha256sum -c --status - \
      || die "micromamba's download does not match its checksum"
    chmod +x "$bin.part"
    mv "$bin.part" "$bin"
  fi
  CONDA_PKGS_DIRS="$TOOLS/mamba/pkgs" MAMBA_ROOT_PREFIX="$TOOLS/mamba" "$bin" --no-rc -r "$TOOLS/mamba" "$@"
}

# system_cc_ok: the system builds C and C++17, with the kernel's input headers (evdev builds against them)
system_cc_ok() {
  local cc cxx tmp ok=1
  cc="$(command -v cc || command -v gcc || true)"
  cxx="$(command -v c++ || command -v g++ || true)"
  [ -n "$cc" ] && [ -n "$cxx" ] || return 1
  tmp="$(mktemp -d)"
  printf '#include <stdio.h>\n#include <linux/input.h>\nint main(void) { return 0; }\n' > "$tmp/t.c"
  printf '#include <optional>\nint main() { std::optional<int> x; return x.has_value(); }\n' > "$tmp/t.cc"
  if "$cc" "$tmp/t.c" -o "$tmp/a" > /dev/null 2>&1 && "$cxx" -std=c++17 "$tmp/t.cc" -o "$tmp/b" > /dev/null 2>&1; then
    ok=0
  fi
  rm -rf "$tmp"
  return "$ok"
}

# The tools beside the Python packages, from conda-forge into .tools/env: uv; ffmpeg; ImageMagick (LIBERO-Plus's
# environment wrapper blurs images with it); the Vulkan loader (SAPIEN 2 links one; requirements/activate.sh uses
# this one where the system has none); CMake, make and, where the system cannot build, GCC, for the three locked
# packages that build from source (egl-probe, evdev, ruckig).
tools() {
  local spec="$TOOLS_SPEC" own_cc=1
  if ! system_cc_ok; then
    own_cc=0
    spec="$spec $COMPILERS_SPEC"
  fi
  if [ "$(cat "$TOOLS/env/.raag-spec" 2> /dev/null)" != "$spec" ]; then
    stage "tools from conda-forge into $TOOLS/env: $spec"
    # shellcheck disable=SC2086  # the spec is a list of packages
    if [ -d "$TOOLS/env/conda-meta" ]; then
      mm install -y -q -p "$TOOLS/env" --override-channels -c conda-forge $spec
    else
      mm create -y -q -p "$TOOLS/env" --override-channels -c conda-forge $spec
    fi
    mm clean -a -y -q > /dev/null || true                      # the downloaded archives
    echo "$spec" > "$TOOLS/env/.raag-spec"
  fi
  # wrappers, so that no other program of the tools' environment comes first on a PATH: ffmpeg and ffprobe in
  # .tools/path, on the PATH requirements/activate.sh sets; CMake and make in .tools/build, for the builds here
  mkdir -p "$TOOLS/path" "$TOOLS/build" "$TOOLS/vulkan"
  local t
  for t in path/ffmpeg path/ffprobe build/cmake build/make; do
    printf '#!/bin/sh\nexec "%s" "$@"\n' "$TOOLS/env/bin/${t#*/}" > "$TOOLS/$t"
    chmod +x "$TOOLS/$t"
  done
  ln -sfn "$TOOLS/env/lib/libvulkan.so.1" "$TOOLS/vulkan/libvulkan.so.1"
  UV="$TOOLS/env/bin/uv"
  export PATH="$TOOLS/build:$PATH"
  if [ "$own_cc" = 0 ]; then
    note "the system cannot build C/C++17 with the kernel's headers: conda-forge's GCC builds instead"
    export CC="$TOOLS/env/bin/gcc" CXX="$TOOLS/env/bin/g++"
    # evdev generates its codes from every linux/input.h it finds (C_INCLUDE_PATH's, and /usr/include's) and must
    # compile against the newest of them: C_INCLUDE_PATH gets a folder with the kernel's headers alone, the system's
    # where it has them, else GCC's own
    local d inc="$TOOLS/env/x86_64-conda-linux-gnu/sysroot/usr/include" asm
    [ -f /usr/include/linux/input.h ] && inc=/usr/include
    asm="$inc/asm"
    [ -d "$asm" ] || asm="$inc/x86_64-linux-gnu/asm"                      # Debian's multiarch layout
    mkdir -p "$TOOLS/kernel-headers"
    for d in linux asm-generic; do ln -sfn "$inc/$d" "$TOOLS/kernel-headers/$d"; done
    ln -sfn "$asm" "$TOOLS/kernel-headers/asm"
    export C_INCLUDE_PATH="$TOOLS/kernel-headers"
  fi
}

# ---- third-party code ------------------------------------------------------------------------------------------------

# fetch URL DIR COMMIT: clone DIR once and check out COMMIT; a link, or a DIR that is not a git checkout, is left alone
fetch() {
  local url=$1 dir=$2 commit=$3
  if [ -L "$dir" ]; then
    note "$dir is a link to your copy: kept as it is"
    return 0
  fi
  if [ -e "$dir" ] && [ ! -e "$dir/.git" ]; then
    note "$dir is not a git checkout: kept as it is"
    return 0
  fi
  [ -e "$dir/.git" ] || git clone -q "$url" "$dir"
  if [ "$(git -C "$dir" rev-parse HEAD)" != "$commit" ]; then
    git -C "$dir" fetch -q origin || true
    git -C "$dir" checkout -q "$commit"
  fi
}

# patch_once DIR PATCH: apply PATCH to the checkout DIR unless it is applied already
patch_once() {
  local dir=$1 patch=$2
  if [ -L "$dir" ] || [ ! -e "$dir/.git" ]; then return 0; fi
  git -C "$dir" apply --reverse --check "$patch" > /dev/null 2>&1 && return 0
  git -C "$dir" apply --whitespace=nowarn "$patch"
}

third_party_maniskill() {
  stage "RL4VLA (the ManiSkill3 fork) and RLinf"
  own RL4VLA_MS third_party/RL4VLA/ManiSkill \
    || fetch https://github.com/gen-robot/RL4VLA.git "$TP/RL4VLA" de46e0174e7ac310255a2836718fcefab28b8963
  fetch https://github.com/RLinf/RLinf.git "$TP/RLinf-src" fc9b565d78a5a3fccaefa9c85123d234585ba229
  patch_once "$TP/RLinf-src" "$REQ/patches/rlinf.patch"
  [ -e "$TP/rlinf" ] || [ -L "$TP/rlinf" ] || ln -s RLinf-src/rlinf "$TP/rlinf"   # `rlinf` is imported from third_party/
}

rlinf_libero() {
  # RLinf's LIBERO, which the venvs carry as an editable install (gym -> gymnasium, as RLinf's installer patches it)
  fetch https://github.com/RLinf/LIBERO.git "$TP/RLinf-LIBERO" 0c5e40cc4ae63e09c14e7df6f74481e9ee8585f7
  local venv_py="$TP/RLinf-LIBERO/libero/libero/envs/venv.py"
  if grep -q "^import gym$" "$venv_py" 2> /dev/null; then
    sed -i 's/^import gym$/import gymnasium as gym/' "$venv_py"
  fi
}

third_party_libero_plus() {
  stage "LIBERO-Recovery, LIBERO-Plus, openpi for the PyTorch server"
  own LIBERO_RECOVERY_ROOT third_party/LIBERO-Recovery \
    || fetch https://github.com/liulin815/LIBERO-Recovery.git "$TP/LIBERO-Recovery" \
      8c175c7239c8542fe5ec195673151b6185dee30e
  if ! own LIBERO_PLUS_ROOT third_party/LIBERO-plus; then
    fetch https://github.com/sylvestf/LIBERO-plus.git "$TP/LIBERO-plus" 4976dc30028e805ff8094b55501d532c48fec182
    patch_once "$TP/LIBERO-plus" "$REQ/patches/libero_plus.patch"
  fi
  fetch https://github.com/Physical-Intelligence/openpi.git "$TP/openpi_clean" 15a9616a00943ada6c20a0f158e3adb39df2ccac
}

third_party_simpler() {
  stage "SimplerEnv-OpenVLA and its ManiSkill2_real2sim"
  fetch https://github.com/DelinQu/SimplerEnv-OpenVLA.git "$TP/SimplerEnv-OpenVLA" ccfe3809766839a2fcfb7a3d3c9abff585189188
  local sub="$TP/SimplerEnv-OpenVLA/ManiSkill2_real2sim"
  if [ -d "$sub" ] && [ ! -e "$sub/.git" ] && [ -z "$(ls -A "$sub")" ]; then
    rmdir "$sub"                                                   # the submodule's empty placeholder
  fi
  fetch https://github.com/allenzren/ManiSkill2_real2sim.git "$sub" 91d154bfd864577f8d2e80f3fc2f8b4d9df9ae5c
}

# ---- venvs -----------------------------------------------------------------------------------------------------------

# lock_venv VENV PYTHON LOCK: VENV with exactly the packages LOCK lists (no resolution: --no-deps), with torch's $CUDA
# build in place of cu128's when the driver asks for it. The few that ship only sources build with the pins of
# locks/build-constraints.txt, and CMake 4 accepts their old CMake files. Every uv call here passes --no-config: the
# repository's pyproject.toml overrides setuptools (RLinf's), which would replace the locked setuptools with one that no
# longer has the pkg_resources SAPIEN imports.
lock_venv() {
  local venv=$1 python=$2 lock=$3 list=$3
  [ -x "$venv/bin/python" ] || "$UV" venv --no-config -q --python "$python" "$venv"
  if [ "$CUDA" != cu128 ]; then
    list="$(mktemp)"
    grep -v -E '^(torch|torchvision|torchaudio)==' "$lock" > "$list"      # torch follows, in its $CUDA build
  fi
  CMAKE_POLICY_VERSION_MINIMUM=3.5 "$UV" pip install --no-config -q --python "$venv/bin/python" --no-deps \
    --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu128 \
    --build-constraint "$REQ/locks/build-constraints.txt" -r "$list"
  if [ "$CUDA" != cu128 ]; then
    # torch, torchvision and torchaudio at the locked versions in their $CUDA build, with the CUDA libraries
    # (nvidia-*-cu12) that build pins in place of CUDA 12.8's
    # shellcheck disable=SC2046  # one argument per package
    "$UV" pip install --no-config -q --python "$venv/bin/python" --index-strategy unsafe-best-match \
      --extra-index-url "$TORCH_INDEX" \
      $(sed -nE "s/^(torch|torchvision|torchaudio)==([^+]+)\+cu128$/\1==\2+$CUDA/p" "$lock")
    rm -f "$list"
  fi
}

venv_oft() {
  stage "the OpenVLA-OFT venv ($OFT_VENV)"
  rlinf_libero
  lock_venv "$OFT_VENV" 3.11.14 "$REQ/locks/openvlaoft-cu128.txt"
  "$UV" pip install --no-config -q --python "$OFT_VENV/bin/python" --no-deps "$TP/openpi/packages/openpi-client" \
    -e "$TP/RLinf-LIBERO"
}

venv_openpi() {
  stage "the openpi venv ($OPENPI_VENV)"
  rlinf_libero
  lock_venv "$OPENPI_VENV" 3.11.14 "$REQ/locks/openpi-cu128.txt"
  "$UV" pip install --no-config -q --python "$OPENPI_VENV/bin/python" --no-deps -e "$TP/openpi" \
    -e "$TP/openpi/packages/openpi-client" -e "$TP/RLinf-LIBERO"
}

venv_simpler() {
  stage "the SimplerEnv venv ($SIMPLER_VENV)"
  lock_venv "$SIMPLER_VENV" 3.11.13 "$REQ/locks/simplerenv-cu128.txt"
  "$UV" pip install --no-config -q --python "$SIMPLER_VENV/bin/python" --no-deps \
    -e "$TP/SimplerEnv-OpenVLA/ManiSkill2_real2sim" -e "$TP/SimplerEnv-OpenVLA"
}

# ---- beside the venvs ------------------------------------------------------------------------------------------------

side_folders_libero_plus() {
  stage "side folders: LIBERO-Plus's imports, MuJoCo 3.3.2, openpi's PyTorch transformers"
  local py="$OPENPI_VENV/bin/python"
  [ -d "$TP/pyoverlay_plus/wand" ] || "$UV" pip install --no-config -q --python "$py" --no-deps \
    --target "$TP/pyoverlay_plus" Wand==0.7.2 scikit-image==0.25.2 lazy_loader==0.6
  [ -d "$TP/pyoverlay_mujoco332/mujoco" ] || "$UV" pip install --no-config -q --python "$py" --no-deps \
    --target "$TP/pyoverlay_mujoco332" mujoco==3.3.2
  if [ ! -d "$TP/pyoverlay_openpi_torch/transformers" ]; then
    # copied, not linked from uv's cache: openpi's PyTorch models then replace a few of transformers' files (openpi's
    # README, PyTorch support), which would otherwise change the cached copy too
    "$UV" pip install --no-config -q --python "$py" --no-deps --link-mode copy --target "$TP/pyoverlay_openpi_torch" \
      transformers==4.53.2 datasets==3.6.0
    cp -r "$TP/openpi_clean/src/openpi/models_pytorch/transformers_replace/." "$TP/pyoverlay_openpi_torch/transformers/"
  fi
}

# the PhysX library SAPIEN's GPU simulation loads, in ~/.sapien, where SAPIEN looks for it (compute nodes without
# internet need it there)
physx_library() {
  local physx="$HOME/.sapien/physx/105.1-physx-5.3.1.patch0" py="$OFT_VENV/bin/python"
  if [ -z "$(ls -A "$physx" 2> /dev/null)" ]; then
    stage "SAPIEN's PhysX GPU library into $physx"
    "$py" - "$physx" << 'EOF'
import io, sys, urllib.request, zipfile
url = ("https://github.com/sapien-sim/physx-precompiled/releases/download/105.1-physx-5.3.1.patch0/linux-so.zip")
with urllib.request.urlopen(url) as r:
    zipfile.ZipFile(io.BytesIO(r.read())).extractall(sys.argv[1])
EOF
  fi
}

# SAM 3's own environment (its transformers 5 cannot join the venvs), made by .tools' micromamba
env_sam3() {
  mm --version > /dev/null
  printf '#!/bin/sh\nexec env CONDA_PKGS_DIRS="%s" MAMBA_ROOT_PREFIX="%s" "%s" --no-rc -r "%s" "$@"\n' \
    "$TOOLS/mamba/pkgs" "$TOOLS/mamba" "$TOOLS/bin/micromamba" "$TOOLS/mamba" > "$TOOLS/conda"
  chmod +x "$TOOLS/conda"
  RAAG_CONDA="$TOOLS/conda" SAM3_ENV_ONLY=1 bash "$PROJ/real_robot/perception/setup_sam3.sh"
}

# ---- components ------------------------------------------------------------------------------------------------------

setup_maniskill() { third_party_maniskill; venv_oft; physx_library; }
setup_libero_plus() {
  third_party_maniskill
  third_party_libero_plus
  venv_oft
  venv_openpi
  side_folders_libero_plus
}
setup_simpler() { third_party_simpler; venv_simpler; }
setup_so101() {
  venv_oft
  stage "the policy server's packages: $SERVER_SPEC"
  # shellcheck disable=SC2086  # the spec is a list of packages
  "$UV" pip install --no-config -q --python "$OFT_VENV/bin/python" --no-deps $SERVER_SPEC
  env_sam3
  mkdir -p "$PROJ"/real_robot/outputs/{datasets,weights,memory_bank}     # what the computers copy to each other
}

main() {
  [ "$#" -ge 1 ] || { usage; exit 0; }
  cd "$PROJ"
  case "$1" in
    -h | --help) usage; return 0 ;;
    maniskill | libero-plus | simpler | all | sam3 | so101) load_paths; prepare ;;
    *) die "unknown component $1 (bash requirements/setup.sh --help)" ;;
  esac
  case "$1" in
    maniskill) setup_maniskill ;;
    libero-plus) setup_libero_plus ;;
    simpler) setup_simpler ;;
    all) setup_maniskill; setup_libero_plus; setup_simpler ;;
    sam3) env_sam3 ;;
    so101) setup_so101 ;;
  esac
}

# run unless sourced (the tests source the functions)
[ "${BASH_SOURCE[0]}" != "$0" ] || main "$@"
