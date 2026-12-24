#!/bin/bash
# ON the dev host: print the kit's progress files from the the scheduler cluster NFS (written by the node's monitor/role containers).
# usage: status.sh [<allocation_id>]   (with a job: also `docker ps` of the kit containers on the node via ${NODE_EXEC})
set -uo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=node/kit.env
. "$KIT/node/kit.env"
LOGIN=${LOGIN:?set LOGIN to the scheduler login host}
ssh -o ConnectTimeout=15 "$LOGIN" "cat '$NS/STATUS.md' 2>/dev/null || echo 'no STATUS.md yet (monitor writes it every 5 min)';
  for f in '$NS'/*/phase.txt; do [ -f \"\$f\" ] && echo \"\$(basename \$(dirname \$f)): \$(cat \$f)\"; done;
  echo '--- remeasure'; tail -5 '$NS/remeasure/REMEASURE.log' 2>/dev/null; echo '--- setup'; head -1 '$NS/setup.txt' 2>/dev/null"
if [ -n "${1:-}" ]; then
  "${SCHEDULER_REMOTE:?set SCHEDULER_REMOTE to the scheduler adapter}" \
    "${NODE_EXEC:?set the scheduler execution command} $1 docker ps --filter name=$CTR_PREFIX --format '{{.Names}} {{.Status}}'"
fi
