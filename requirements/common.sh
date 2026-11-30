# Shared by setup.sh, download.sh and check.sh, which source it: the folders, the messages, the files' paths.
# shellcheck shell=bash disable=SC2034  # (the scripts use what is set here)
set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
TP="$PROJ/third_party"
REQ="$PROJ/requirements"
VENV_ROOT="${VENV_ROOT:-$PROJ}"
TOOLS="$VENV_ROOT/.tools"
OFT_VENV="$VENV_ROOT/.venv-openvla-oft"
OPENPI_VENV="$VENV_ROOT/.venv-openpi"
SIMPLER_VENV="$VENV_ROOT/.venv-simplerenv"

# a file of each of ManiSkill3's assets in MS_ASSET_DIR (default ~/.maniskill): their folders appear before their files
MS_BRIDGE=data/tasks/bridge_v2_real2sim_dataset/stages/bridge_table_1_v1.glb
MS_WIDOWX=data/robots/widowx/wx250s.urdf

stage() { echo "=== [$(date '+%F %T')] $*"; }
note() { echo "[${SCRIPT:-raag}] $*"; }
die() { echo "[${SCRIPT:-raag}] $*" >&2; exit 1; }

# usage: the comment at the head of the script that is running
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

# ---- paths -----------------------------------------------------------------------------------------------------------

# PATHS: every path key's place as the code has it (raag/paths.py), read with any Python there is; empty without one
declare -A PATHS=()
load_paths() {
  local venv py key place
  for venv in "$OFT_VENV" "$OPENPI_VENV" "$SIMPLER_VENV" ""; do
    py="$venv/bin/python"
    [ -n "$venv" ] || py="$(command -v python3 || true)"
    [ -x "$py" ] || continue
    while IFS=$'\t' read -r key place; do PATHS[$key]="$place"; done < <(cd "$PROJ" && "$py" -c "
from raag import paths
for key in paths.DEFAULT:
    try:
        print(key, paths.path(key), sep='\t')
    except KeyError:
        pass" 2> /dev/null)
    if [ "${#PATHS[@]}" -gt 0 ]; then return 0; fi
  done
}

# dir_of KEY DEFAULT: the place of KEY: RAAG_<KEY> where it is set, else its entry in raag/paths.py, else DEFAULT
dir_of() {
  local v="RAAG_$1"
  v="${!v:-${PATHS[$1]:-$2}}"
  case "$v" in /*) echo "$v" ;; *) echo "$PROJ/$v" ;; esac
}

# own KEY DEFAULT: KEY is set to another place than DEFAULT, the one the scripts fill
own() {
  if [ "$(dir_of "$1" "$2")" = "$PROJ/$2" ]; then return 1; fi
  note "$1: your copy, $(dir_of "$1" "$2")"
}
