#!/bin/bash
# The inference computer in one command, until Ctrl+C: the policy (OpenVLA-OFT) with RAAG, which reads the memory here,
# answers the robot computer on port 8777; SAM 3, which only it asks, runs beside it. The checkpoint is a folder, or the
# name of one in real_robot/outputs/weights; its weights are merged onto OpenVLA-7B the first time. The port is open to
# this computer alone, and the robot computer reaches it through an SSH tunnel (docs/REAL_ROBOT.md). Options after the
# checkpoint: --host 0.0.0.0 --token-file FILE opens it to a private network, for clients that have the token.
#
#   bash real_robot/scripts/serve.sh so101_oft_disc_delta80_v1--3640_chkpt
SCRIPT=serve
# shellcheck source=requirements/common.sh
. "$(dirname "${BASH_SOURCE[0]}")/../../requirements/common.sh"

# in_env NAME COMMAND...: COMMAND in an environment of requirements/activate.sh
in_env() (
  set +eu
  # shellcheck source=requirements/activate.sh
  . "$REQ/activate.sh" "$1" > /dev/null
  shift
  exec "$@"
)

main() {
  local env checkpoint=${1:-} merged policy sam3
  case "$checkpoint" in "" | -*) usage; exit 0 ;; esac
  shift
  cd "$PROJ"
  for env in "$OFT_VENV" "$TOOLS/mamba/envs/sam3-so101"; do
    [ -x "$env/bin/python" ] || die "$env is missing: bash requirements/setup.sh so101"
  done
  if [ ! -d "$checkpoint" ]; then
    checkpoint="$(in_env so101 python -c 'from raag import paths; print(paths.path("SO101_WEIGHTS"))')/$checkpoint"
    [ -d "$checkpoint" ] || die "no checkpoint $checkpoint"
  fi
  in_env so101 python -m real_robot.openvla_oft.materialize_checkpoint --checkpoint "$checkpoint"
  merged="$(in_env so101 python -m real_robot.openvla_oft.materialize_checkpoint --checkpoint "$checkpoint" | tail -n 1)"

  set -m                                                  # a process group for each server, which ends as a whole
  in_env so101 python -m real_robot.openvla_oft.deploy_so101 --checkpoint "$merged" --execute "$@" &
  policy=$!
  in_env sam3 python -m real_robot.perception.sam3_http_server &
  sam3=$!
  # shellcheck disable=SC2064  # (the two process groups are known now)
  trap "kill -- -$policy -$sam3 2> /dev/null" EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  note "serving $merged on port 8777, with SAM 3 and RAAG; Ctrl+C stops them"
  in_env so101 python -m real_robot.openvla_oft.deploy.rollout || true     # the memories and the calibration it has
  wait -n || true
  die "a server has ended (above)"
}

main "$@"
