#!/bin/bash
# ON the dev host, detached (launch_all.sh starts it): wait until the capture job #1 left GPUs 4-7 (NFS
# $NS/kfcap/DONE, or CAPTURE_FAIL in $NS/kfcap/phase.txt), then start gpu-burn on GPUs 6,7 via launch_all.sh --only burn.
# usage: burn_after_kfcap.sh <spur_job>     (polls every 2 min, gives up after 12 h). Deletes nothing.
set -uo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
JOB=${1:?job}; MODE=${2:-start}     # start: launch the burn at DONE; stop: stop the burn on $BURN_STOP_AT_DONE at DONE
# shellcheck source=node/kit.env
. "$KIT/node/kit.env"
LOGIN=${LOGIN:-spur005}
for _ in $(seq 360); do
  st=$(ssh -o ConnectTimeout=15 -o BatchMode=yes "$LOGIN" "test -f '$NS/kfcap/DONE' && echo DONE || cat '$NS/kfcap/phase.txt' 2>/dev/null" 2>/dev/null)
  case "$st" in DONE*|*CAPTURE_FAIL*|*MODEL_COPY_FAIL*|*MODEL_SRC_FAIL*)
    if [ "$MODE" = stop ]; then
      echo "$(date -u +%FT%TZ) kfcap: $st -> stop burn on GPU $BURN_STOP_AT_DONE"
      exec env GPU_STRESS_DIR="$NFS_ROOT/gpuburn" bash "${BURN:-$HOME/.claude/skills/gpu-burn/scripts/gpuburn.sh}" "crusoe:$JOB" stop "$BURN_STOP_AT_DONE"
    fi
    echo "$(date -u +%FT%TZ) kfcap: $st -> burn"; exec env BURN_NOW=1 bash "$KIT/launch_all.sh" "$JOB" --only burn ;; esac
  sleep 120
done
echo "$(date -u +%FT%TZ) gave up waiting for kfcap"
