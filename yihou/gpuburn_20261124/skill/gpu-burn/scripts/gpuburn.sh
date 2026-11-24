#!/bin/bash
# gpuburn.sh <target> <start|stop|status> [gpus|all] [image]
#   target: local            this host
#           ssh:<host>       any host reachable by ssh with docker
#           crusoe:<jobid>   a held crusoe (spur) job, via `spur exec` on a login node
#   gpus:   comma list of GPU indices as rocm-smi numbers them (0,3,7) or "all"
#   image:  optional docker image with torch; default: auto-pick a local one on the target
# Examples:  gpuburn.sh local start 6,7     gpuburn.sh crusoe:306289 stop all     gpuburn.sh local status
set -euo pipefail
[ $# -ge 2 ] || { sed -n 2,9p "$0"; exit 2; }
TARGET=$1; shift
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
B64=$(base64 -w0 "$HERE/gpuburn.py")
PAYLOAD=$(sed "s|__GPUBURN_B64__|$B64|" "$HERE/burn_host.sh")
ENVS=""; for v in BURN_LOAD BURN_N BURN_BURST_MS BURN_POLL_S GPUBURN_IMAGE; do
  [ -n "${!v:-}" ] && ENVS+="$v=$(printf '%q' "${!v}") "; done
ARGS=$(printf '%q ' "$@")
case "$TARGET" in
  local)    env ${ENVS} bash -c "$PAYLOAD" burn_host.sh "$@" ;;
  ssh:*)    printf '%s' "$PAYLOAD" | ssh -o BatchMode=yes "${TARGET#ssh:}" "env ${ENVS} bash -s -- $ARGS" ;;
  crusoe:*) P64=$(printf '%s' "$PAYLOAD" | base64 -w0)
            # spur exec starts at / without our env: decode the payload there and run it
            "${SPUR_REMOTE:-$HOME/.claude/skills/machine-pool/scripts/spur_remote.sh}" \
              "spur exec ${TARGET#crusoe:} bash -c 'cd /tmp && echo $P64 | base64 -d > /tmp/yihou-gpuburn-host.sh && env ${ENVS} bash /tmp/yihou-gpuburn-host.sh $ARGS'" ;;
  *) echo "unknown target $TARGET (local | ssh:<host> | crusoe:<jobid>)" >&2; exit 2 ;;
esac
