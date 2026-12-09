#!/usr/bin/env bash
# Runs HERE. Node snapshot: our containers, GPU use, disk, newest kit logs (tail), model staging state.
# Usage: status.sh <job> [lines=15]
set -euo pipefail
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
job=${1:?job}; n=${2:-15}
R=${SPUR_REMOTE:-~/.claude/skills/machine-pool/scripts/spur_remote.sh}  # SPUR_REMOTE: dry-run stub only
inner="hostname; date -u +%FT%TZ; docker ps --format '{{.Names}} {{.Status}}' | grep -E 'yihou' ;
rocm-smi --showuse 2>/dev/null | grep -E '^(GPU|card)\\[?[0-9]' | head -8; df -h $LOC | tail -1;
cat $MODEL/.complete 2>/dev/null && echo model-staged || du -sh $MODEL 2>/dev/null;
for f in \$(ls -t $LOC/logs/*.log 2>/dev/null | head -3); do echo == \$f; tail -n $n \$f; done"
timeout 120 "$R" "spur exec $job -- bash -c $(printf %q "$inner")" < /dev/null
