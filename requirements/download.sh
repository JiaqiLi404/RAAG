#!/bin/bash
# RAAG's models, datasets and memories (docs/DATA.md), once setup.sh has built the benchmark's environment. Each file
# goes to its path key's place in raag/paths.py, which the code reads too: RAAG_<KEY> where that is set, else the key's
# entry there. A file that is there stays as it is, whoever put it there; only an unfinished download goes on.
#
#   bash requirements/download.sh all                    everything of the three benchmarks
#   bash requirements/download.sh libero-plus            one benchmark's models, datasets and memory (libero-plus |
#                                                        simpler | maniskill)
#   bash requirements/download.sh models [NAME ...]      models, without a name all of the three benchmarks:
#                                                          libero-plus    pi05 pi0 oft-libero
#                                                          simpler        openvla spatialvla dinov2
#                                                          maniskill      oft-base oft-grpo oft-ppo
#                                                          optional       sam3 sam3-finetuned
#   bash requirements/download.sh datasets [NAME ...]    datasets, without a name all: libero-plus failurebench
#                                                        maniskill
#   bash requirements/download.sh memories [NAME ...]    memories, without a name all: libero-plus simpler maniskill
#                                                          optional       sam3-episodes, libero-sam3, calibration, maniskill-grpo
#   bash requirements/download.sh so101 [NAME ...]       the SO-ARM101's releases, without a name all: weights (the
#                                                        checkpoints), datasets (with the memories), objects (print project)
#   bash requirements/download.sh list                   every file: its path key, its path, found or missing
#   bash requirements/download.sh login                  log in to Hugging Face (SAM 3 is gated: request access first)
SCRIPT=download
# shellcheck source=requirements/common.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

HF_NS="${RAAG_HF_NS:-skylake404}"
HF_RAAG="$HF_NS/RAAG"
HF_FAILUREBENCH="$HF_NS/FailureBench"

# the Hugging Face CLI of a venv present
hf_cli() {
  local v
  for v in "$OPENPI_VENV" "$OFT_VENV" "$SIMPLER_VENV" "$TOOLS/mamba/envs/sam3-so101"; do
    if [ -x "$v/bin/hf" ]; then "$v/bin/hf" "$@"; return; fi
  done
  die "no environment is there yet: bash requirements/setup.sh <benchmark> first (docs/INSTALL.md)"
}

# ---- models ----------------------------------------------------------------------------------------------------------

# Every model: its name, its path key (raag/paths.py), its source, and the revision our numbers used. Its folder is the
# key's, by default models/ and the source's name (model_dir).
MODELS="
oft-base   OFT_BASE_MAIN     RLinf/RLinf-OpenVLAOFT-ManiSkill-Base-Main    950112687b2003ba425863d7ed2c4624f5fcc370
oft-base   OFT_BASE_LORA     RLinf/RLinf-OpenVLAOFT-ManiSkill-Base-Lora    102dc3c7cd4262a4f28a8cf303d792bcd68b7058
oft-grpo   OFT_GRPO          RLinf/RLinf-OpenVLAOFT-GRPO-ManiSkill3-25ood  cf4b6c5a1181c1055c6ab4500d1173b6db9e5ffa
oft-ppo    OFT_PPO           RLinf/RLinf-OpenVLAOFT-PPO-ManiSkill3-25ood   3697bf84eaa7a7c6072e07b9451ca4c780cf7bed
pi05       PI05_LIBERO_CKPT  gs://openpi-assets/checkpoints/pi05_libero    -
pi05       OPENPI_DATA_HOME  RLinf/openpi_tokenizer                        befaa248e4f82954b625a421658f933dfd1a97a0
pi0        PI0_LIBERO_CKPT   gs://openpi-assets/checkpoints/pi0_libero     -
pi0        OPENPI_DATA_HOME  RLinf/openpi_tokenizer                        befaa248e4f82954b625a421658f933dfd1a97a0
oft-libero OFT_LIBERO_CKPT   moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10 638918f3d1c2e43a39a8a20772bdb8b91835e4b7
openvla    OPENVLA_7B        openvla/openvla-7b                            47a0ec7fc4ec123775a391911046cf33cf9ed83f
spatialvla SPATIALVLA_BRIDGE IPEC-COMMUNITY/spatialvla-4b-224-sft-bridge   cfb5ff76f7545d07c134f33810d8bf4070b5d517
dinov2     DINOV2_SMALL      facebook/dinov2-small                         ed25f3a31f01632728cabb09d1542f84ab7b0056
sam3       SAM3              facebook/sam3                                 3c879f39826c281e95690f02c7821c4de09afae7"
MODEL_NAMES="maniskill | libero-plus | simpler, or oft-base, oft-grpo, oft-ppo, pi05, pi0, oft-libero, openvla, \
spatialvla, dinov2, sam3, sam3-finetuned"

# names_of WHICH: the models of a benchmark, or the one model
names_of() {
  case "$1" in
    maniskill) echo oft-base oft-grpo oft-ppo ;;
    libero-plus) echo pi05 pi0 oft-libero ;;
    simpler) echo openvla spatialvla dinov2 ;;
    *) echo "$1" ;;
  esac
}

# model_dir KEY SOURCE: the folder of a row of MODELS
model_dir() {
  local name="${2##*/}"
  case "$2" in
    gs://*) name="${name}_pytorch" ;;                  # openpi's JAX checkpoint, converted
    RLinf/openpi_tokenizer) name=.openpi ;;            # openpi's cache, where it looks for its tokenizer
  esac
  dir_of "$1" "models/$name"
}

# hf_into DIR MARK HF-ARGUMENTS: hf download into DIR, marked as unfinished until it has ended
hf_into() {
  local dir=$1 mark="$1/.cache/$2.part"
  shift 2
  mkdir -p "$dir/.cache"
  touch "$mark"
  hf_cli download "$@" --local-dir "$dir"
  rm -f "$mark"
}

# model_there DIR SOURCE: DIR holds the model, with all its weight files (as many as the shards' names say)
model_there() {
  local f n
  if [ -e "$1/.cache/raag.part" ]; then return 1; fi
  case "$2" in
    gs://*) [ -e "$1/model.safetensors" ] && [ -e "$1/assets/physical-intelligence/libero/norm_stats.json" ]
            return ;;
    RLinf/openpi_tokenizer) [ -e "$1/big_vision/paligemma_tokenizer.model" ]
            return ;;
  esac
  if [ ! -e "$1/config.json" ] && [ ! -e "$1/adapter_config.json" ]; then return 1; fi
  for f in "$1"/model-*-of-*.safetensors; do
    [ -e "$f" ] || break
    n="${f##*-of-}"
    n="${n%.safetensors}"
    [ "$(find -H "$1" -maxdepth 1 -name "model-*-of-$n.safetensors" | wc -l)" -eq "$((10#$n))" ]
    return
  done
  for f in "$1"/*.safetensors "$1"/*.bin; do
    if [ -e "$f" ]; then return 0; fi
  done
  return 1
}

# model KEY SOURCE REVISION: a row of MODELS into its folder, unless that holds it (a copy of your own stays as it is)
model() {
  local dir
  dir="$(model_dir "$1" "$2")"
  if model_there "$dir" "$2"; then
    note "there: $dir"
    return 0
  fi
  case "$2" in
    gs://*) pi_pytorch "${2##*/}" "$dir"
            return ;;
    facebook/sam3) hf_cli auth whoami > /dev/null 2>&1 \
      || die "SAM 3 is gated: request access (https://huggingface.co/$2), then bash requirements/download.sh login" ;;
  esac
  stage "$2 -> $dir"
  hf_into "$dir" raag "$2" --revision "$3"
}

# pi_pytorch NAME DIR: openpi's JAX checkpoint NAME (gs://openpi-assets, 12 GB) converted to PyTorch by openpi's own
# script, in bfloat16, into DIR, with the checkpoint's normalization statistics beside it. A copy in openpi's cache is
# used and kept; else the checkpoint is downloaded into DIR.jax and removed at the end. Two conversions' files differ in
# one tensor, the action expert's lm_head: the JAX checkpoint has none, so it keeps a random initialization, and openpi
# never calls it (pi05_libero: the other 811 tensors are, bit for bit, those of the checkpoint our numbers used)
pi_pytorch() {
  local name=$1 out=$2 avail pp home ckpt=""
  if [ ! -x "$OPENPI_VENV/bin/python" ] || [ ! -d "$TP/pyoverlay_openpi_torch/transformers" ]; then
    die "pi0 and pi0.5 are converted in the openpi venv: bash requirements/setup.sh libero-plus first"
  fi
  if [ -e "$out" ] && ! rmdir "$out" 2> /dev/null; then
    die "$out is there, but is not a converted checkpoint (model.safetensors, assets/): move it away and rerun"
  fi
  stage "openpi's $name, converted to PyTorch -> $out"
  avail="$(awk '/^MemAvailable:/ { printf "%d", $2 / 1048576 }' /proc/meminfo)"
  [ "$avail" -ge 45 ] || note "the conversion needs up to 45 GB of memory, and $avail GB are free: it may be killed"
  pp="$TP/pyoverlay_openpi_torch:$TP/openpi_clean/src:$TP/openpi_clean/packages/openpi-client/src"
  for home in "${OPENPI_DATA_HOME:-}" "$HOME/.cache/openpi" "$(dir_of OPENPI_DATA_HOME models/.openpi)"; do
    home="$home/openpi-assets/checkpoints/$name"
    # (one from before 2025-02-06 is an earlier pi0_libero, which openpi itself would download again)
    if [ -d "$home/params" ] && [ -d "$home/assets" ] && [ -n "$(find "$home" -maxdepth 0 -newermt 2025-02-06)" ]; then
      note "the JAX checkpoint: openpi's cached copy, $home"
      ckpt="$home"
      break
    fi
  done
  if [ -z "$ckpt" ]; then
    ckpt="$(PATH="$OPENPI_VENV/bin:$PATH" OPENPI_DATA_HOME="$out.jax" PYTHONPATH="$pp" \
      "$OPENPI_VENV/bin/python" -c "from openpi.shared import download
print(download.maybe_download('gs://openpi-assets/checkpoints/$name'))" | tail -n1)"
  fi
  rm -rf "$out.part"
  # run beside the checkpoint and given its name alone: openpi's script takes any path with "pi05" in it for a pi0.5
  (
    cd "$(dirname "$ckpt")"
    JAX_PLATFORMS=cpu PYTHONPATH="$pp" "$OPENPI_VENV/bin/python" \
      "$TP/openpi_clean/examples/convert_jax_model_to_pytorch.py" --checkpoint_dir "$name" --config_name "$name" \
      --output_path "$out.part" --precision bfloat16
  )
  rm -rf "$out.part/assets"                          # openpi's script copies an assets/ beside the checkpoint, if any
  cp -r "$ckpt/assets" "$out.part/assets"
  mv "$out.part" "$out"
  rm -rf "$out.jax"
}

# models [NAME ...]: a benchmark's, or single ones; by default the three benchmarks'
models() {
  local which want name key source rev hit
  [ "$#" -ge 1 ] || set -- maniskill libero-plus simpler
  for which in "$@"; do
    if [ "$which" = sam3-finetuned ]; then
      raag_asset models/sam3_finetuned "$(dir_of SAM3_FT models/sam3_finetuned)"
      continue
    fi
    for want in $(names_of "$which"); do
      hit=0
      while read -r -u 3 name key source rev; do
        [ "$name" = "$want" ] || continue
        hit=1
        model "$key" "$source" "$rev"
      done 3<<< "$MODELS"
      [ "$hit" = 1 ] || die "models: no $want ($MODEL_NAMES)"
    done
  done
}

# ---- datasets and memories -------------------------------------------------------------------------------------------

# fetch_release REPO TYPE PATTERN TARGET [PART]: the files matching PATTERN of a Hugging Face REPO of ours (TYPE dataset
# | model) into TARGET, unless what they would fill (TARGET, or its folder PART) is there
fetch_release() {
  local part="${5:-}" dir mark
  mark="raag-${part//\//-}"
  dir="$4${part:+/$part}"
  if [ ! -e "$4/.cache/$mark.part" ] \
    && [ -n "$(find -H "$dir" -mindepth 1 -maxdepth 1 ! -name .cache -print -quit 2> /dev/null)" ]; then
    note "there: $dir"
    return 0
  fi
  stage "$1 ($3) -> ${4#"$PROJ"/}"
  hf_into "$4" "$mark" "$1" --repo-type "$2" --include "$3"
}

raag_asset() {
  local py
  for py in "$OPENPI_VENV/bin/python" "$OFT_VENV/bin/python" "$SIMPLER_VENV/bin/python" \
      "$TOOLS/mamba/envs/sam3-so101/bin/python" "$(command -v python3 || true)"; do
    if [ -x "$py" ] && "$py" -c 'import huggingface_hub' 2>/dev/null; then
      "$py" "$REQ/hub_asset.py" "$HF_RAAG" "$@"
      return
    fi
  done
  die "no Hugging Face environment: run requirements/setup.sh for your benchmark first"
}

# ManiSkill3's assets (bridge_v2_real2sim, widowx250s) into MS_ASSET_DIR (default ~/.maniskill)
assets_maniskill() {
  local ms="${MS_ASSET_DIR:-$HOME/.maniskill}" a file dir
  for a in "bridge_v2_real2sim:$MS_BRIDGE" "widowx250s:$MS_WIDOWX"; do
    file="$ms/${a#*:}"
    dir="$ms/$(cut -d/ -f1-3 <<< "${a#*:}")"
    if [ -e "$file" ]; then
      note "there: $dir"
      continue
    fi
    # ManiSkill's downloader deletes the folder it fills
    if [ -e "$dir" ] && ! rmdir "$dir" 2> /dev/null; then
      die "$dir is there, but without $(basename "$file"): move it away and rerun"
    fi
    [ -x "$OFT_VENV/bin/python" ] || die "no ManiSkill3 environment: bash requirements/setup.sh maniskill first"
    stage "ManiSkill3's ${a%%:*} assets -> $dir"
    MS_ASSET_DIR="$ms" "$OFT_VENV/bin/python" -m mani_skill.utils.download_asset "${a%%:*}" -y
  done
}

# LIBERO-Plus's assets, of the archive's 448,799 files (9 GB) the 23,870 its tasks use (3.5 GB): all but new_objects/,
# and of those the 13 objects any of its tasks places
PLUS_OBJECTS="bag_of_yeast/ibvtik bottle_of_alfredo_sauce/xwzqjr bottle_of_antihistamines/agavwx
  bottle_of_aspirin/psvktc bottle_of_baby_oil/xpdlrr bottle_of_barbecue_sauce/nkqvex box_of_shampoo/bclpiq
  box_of_vegetable_juice/jsnnlv box_of_yogurt/jkemqc boxed_ink_cartridge/oinelo can_of_sardines/dpgmry
  can_of_soda/bfrzvk canned_food/acgdtc"

assets_libero_plus() {
  local link dir="$PROJ/data/LIBERO-plus"
  link="$(dir_of LIBERO_PLUS_ROOT third_party/LIBERO-plus)/libero/libero/assets"
  if [ -e "$link/scenes" ]; then return 0; fi
  if [ -e "$link" ] && [ ! -L "$link" ]; then die "$link is there but holds no scenes/: move it away and rerun"; fi
  [ -d "$(dirname "$link")" ] || die "LIBERO-Plus's code is not there: bash requirements/setup.sh libero-plus first"
  if [ ! -d "$dir/assets" ]; then
    [ -x "$OPENPI_VENV/bin/python" ] || die "no LIBERO-Plus environment: bash requirements/setup.sh libero-plus first"
    stage "LIBERO-Plus's assets (Sylvest/LIBERO-plus, 6.4 GB) -> data/LIBERO-plus/assets"
    [ -f "$dir/assets.zip" ] || hf_cli download Sylvest/LIBERO-plus assets.zip --repo-type dataset \
      --revision dd2bd61b7d9a6fef1abc52d606e983b41886a149 --local-dir "$dir"
    rm -rf "$dir/assets.part"
    # shellcheck disable=SC2086  # one argument per object
    "$OPENPI_VENV/bin/python" -I - "$dir/assets.zip" "$dir/assets.part" $PLUS_OBJECTS << 'EOF'
import os, shutil, sys, zipfile
archive, out, keep = sys.argv[1], sys.argv[2], tuple(f"new_objects/{o}/" for o in sys.argv[3:])
with zipfile.ZipFile(archive) as z:
    for info in z.infolist():
        path = info.filename.partition("/assets/")[2]                # assets/ lies several folders deep in the archive
        if not path or info.is_dir() or ".." in path.split("/"):
            continue
        if path.startswith("new_objects/") and not path.startswith(keep):
            continue
        target = os.path.join(out, path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with z.open(info) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
EOF
    mv "$dir/assets.part" "$dir/assets"
    rm -f "$dir/assets.zip"
  fi
  ln -sfn "$dir/assets" "$link"
}

# datasets [NAME ...]: by default the three that are downloaded
datasets() {
  local which
  [ "$#" -ge 1 ] || set -- maniskill failurebench libero-plus
  for which in "$@"; do
    case "$which" in
      maniskill)    assets_maniskill ;;
      failurebench) HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}" \
                      fetch_release "$HF_FAILUREBENCH" dataset "*" "$(dir_of FAILURE_BENCH outputs/data/FailureBench)" ;;
      libero-plus)  assets_libero_plus ;;
      simpler)      note "SimplerEnv's scenes and objects come with its code: bash requirements/setup.sh simpler" ;;
      *) die "datasets: no $which (maniskill | failurebench | libero-plus | simpler)" ;;
    esac
  done
}

# memories [NAME ...]: by default the three benchmarks'
memories() {
  local which part parts memory
  [ "$#" -ge 1 ] || set -- maniskill libero-plus simpler
  memory="$(dir_of OUTPUTS outputs)/memory"
  for which in "$@"; do
    case "$which" in
      maniskill)     parts="maniskill_25main/v1" ;;
      maniskill-grpo) parts="maniskill_25main/v1_grpo" ;;
      libero-plus)   parts="libero/p1 libero/p2" ;;
      libero-sam3)
        raag_asset memories/libero/sam3looks.pkl "$memory/libero/sam3looks.pkl" --file
        parts="libero/sam3look" ;;
      calibration)
        raag_asset memories/libero/robot_anchors.npz "$memory/libero/robot_anchors.npz" --file
        raag_asset memories/maniskill_25main/gripper_anchor.json "$memory/maniskill_25main/gripper_anchor.json" --file
        continue ;;
      simpler)       parts="simpler_bridge/v1_svla" ;;
      sam3-episodes)
        raag_asset training/sam3/evaluation_frames.jsonl "$(dir_of OUTPUTS outputs)/training/sam3/evaluation_frames.jsonl" --file
        parts="simpler_bridge/v1_jepa libero_spatial/s5 libero_object/s5 libero_goal/s5 libero_10/s5" ;;
      *) die "memories: no $which (maniskill | maniskill-grpo | libero-plus | libero-sam3 | calibration | simpler | sam3-episodes)" ;;
    esac
    for part in $parts; do raag_asset "memories/$part.zip" "$memory/$part"; done
  done
}

so101() {
  local robot weights memory destination part name
  robot="$(dir_of SO101_OUTPUTS real_robot/outputs)"
  weights="$(dir_of SO101_WEIGHTS "$robot/weights")"
  memory="$(dir_of SO101_MEMORY "$robot/memory_bank")"
  [ "$#" -ge 1 ] || set -- weights datasets objects
  for part in "$@"; do
    case "$part" in
      weights)
        for name in so101_oft_disc_delta80_v1--3640_chkpt so101_oft_disc_carrot30_from_delta80_v1--900_chkpt; do
          raag_asset "so101/weights/$name" "$weights/$name"
        done ;;
      datasets)
        for name in so101_raag_pick_place so101_raag_pick_place_phase2 so101_carrot_white_plate \
            so101_raag_hdf5 so101_raag_hdf5_phase2 so101_raag_hdf5_v2_delta so101_carrot_white_plate_hdf5_delta \
            so101_rlds_v2_delta so101_rlds_carrot30_delta; do
          destination="$robot/datasets/$name"
          case "$name" in
            so101_raag_pick_place) destination="$(dir_of SO101_LEROBOT "$destination")" ;;
            so101_raag_hdf5) destination="$(dir_of SO101_HDF5_ABS "$destination")" ;;
            so101_raag_hdf5_v2_delta) destination="$(dir_of SO101_HDF5 "$destination")" ;;
          esac
          raag_asset "so101/datasets/$name.zip" "$destination"
        done
        for name in v1 carrot30_v1; do raag_asset "so101/memory_bank/$name.zip" "$memory/$name"; done ;;
      objects | 3D_print_objects)
        name=so101_five_props.3mf
        raag_asset "so101/3D_print_objects/$name" "$robot/3D_print_objects/$name" --file ;;
      *) die "so101: no $part (weights | datasets | 3D_print_objects)" ;;
    esac
  done
}

# benchmark NAME: its models, its datasets, its memory
benchmark() {
  case "$1" in
    maniskill) models maniskill; datasets maniskill failurebench; memories maniskill ;;
    libero-plus) models libero-plus; datasets libero-plus; memories libero-plus ;;
    simpler) models simpler; memories simpler ;;
  esac
}

# ---- list ------------------------------------------------------------------------------------------------------------

# line STATE KEY PLACE COMMAND: a line of the list
line() {
  if [ "$1" = 0 ]; then
    printf '  found    %-18s %s\n' "$2" "$3"
  else
    printf '  missing  %-18s %s    (bash requirements/%s)\n' "$2" "$3" "$4"
  fi
}

# have KEY PLACE COMMAND: PLACE exists
have() {
  local state=1
  if [ -e "$2" ]; then state=0; fi
  line "$state" "$@"
}

# list_files: what the benchmarks read from disk, with each file's path key: there or missing, and the command that
# gets it
list_files() {
  local bench want name key source rev dir bank ms memory state seen=" "
  ms="${MS_ASSET_DIR:-$HOME/.maniskill}"
  memory="$(dir_of OUTPUTS outputs)/memory"
  for bench in maniskill libero-plus simpler; do
    stage "$bench"
    for want in $(names_of "$bench"); do
      while read -r -u 3 name key source rev; do
        [ "$name" = "$want" ] || continue
        dir="$(model_dir "$key" "$source")"
        case "$seen" in *" $dir "*) continue ;; esac                           # a file two models share
        seen="$seen$dir "
        state=1
        if model_there "$dir" "$source"; then state=0; fi
        line "$state" "$key" "$dir" "download.sh models $name"
      done 3<<< "$MODELS"
    done
    case "$bench" in
      maniskill)
        have RL4VLA_MS "$(dir_of RL4VLA_MS third_party/RL4VLA/ManiSkill)/mani_skill" "setup.sh maniskill"
        have MS_ASSET_DIR "$ms/$MS_BRIDGE" "download.sh datasets maniskill"
        have MS_ASSET_DIR "$ms/$MS_WIDOWX" "download.sh datasets maniskill"
        have FAILURE_BENCH "$(dir_of FAILURE_BENCH outputs/data/FailureBench)" "download.sh datasets failurebench"
        have OUTPUTS "$memory/maniskill_25main/v1" "download.sh memories maniskill" ;;
      libero-plus)
        dir="$(dir_of LIBERO_RECOVERY_ROOT third_party/LIBERO-Recovery)"
        have LIBERO_RECOVERY_ROOT "$dir/LIBERO" "setup.sh libero-plus"
        dir="$(dir_of LIBERO_PLUS_ROOT third_party/LIBERO-plus)"
        have LIBERO_PLUS_ROOT "$dir/libero/libero/bddl_files" "setup.sh libero-plus"
        have LIBERO_PLUS_ROOT "$dir/libero/libero/assets/scenes" "download.sh datasets libero-plus"
        for bank in p1 p2; do have OUTPUTS "$memory/libero/$bank" "download.sh memories libero-plus"; done ;;
      simpler)
        have "" "$TP/SimplerEnv-OpenVLA/ManiSkill2_real2sim/data" "setup.sh simpler"
        have OUTPUTS "$memory/simpler_bridge/v1_svla" "download.sh memories simpler" ;;
    esac
  done
  stage "optional"
  have SAM3 "$(dir_of SAM3 models/sam3)/config.json" "download.sh models sam3"
  have SAM3_FT "$(dir_of SAM3_FT models/sam3_finetuned)/config.json" "download.sh models sam3-finetuned"
}

main() {
  [ "$#" -ge 1 ] || { usage; exit 0; }
  cd "$PROJ"
  load_paths
  local what=$1 b
  shift
  case "$what" in
    -h | --help) usage ;;
    maniskill | libero-plus | simpler) benchmark "$what" ;;
    all) for b in maniskill libero-plus simpler; do benchmark "$b"; done ;;
    models) models "$@" ;;
    datasets) datasets "$@" ;;
    memories) memories "$@" ;;
    so101) so101 "$@" ;;
    list) list_files ;;
    login) hf_cli auth login ;;
    *) die "unknown command $what (bash requirements/download.sh --help)" ;;
  esac
}

# run unless sourced (the tests source the functions)
[ "${BASH_SOURCE[0]}" != "$0" ] || main "$@"
