#!/usr/bin/env bash
# wait_event.sh (12-15 16:3x): runs watch_up4.sh, echoes its MON lines, and exits at the first one that needs action
# (an entry ended, a failure, a stall, a preemption, a pause, no job left, a queue on its last entry, a job state
# change), printing "EVENT: <line>". A blocking wait on this process returns when something needs attention.
# The first SKIP_S seconds are skipped: watch_up4.sh prints the current job state when it starts.
EVENTS=${EVENTS:-'END |FAIL|NOT |INVALID|died|PREEMPTED|STALL|IDLE|PAUSE|QUEUE-LOW|SQUEUE|timed out|MISMATCH|ending'}
SKIP_S=${SKIP_S:-45}
exec 3< <(exec bash /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/watch_up4.sh)
wpid=$!
trap 'pkill -P "$wpid" 2> /dev/null; kill "$wpid" 2> /dev/null' EXIT
start=$(date +%s)
while IFS= read -r line <&3; do
    echo "$line"
    (( $(date +%s) - start < SKIP_S )) && continue
    if grep -qE "$EVENTS" <<<"$line"; then
        echo "EVENT $(date -u +%FT%TZ): $line"
        exit 0
    fi
done
