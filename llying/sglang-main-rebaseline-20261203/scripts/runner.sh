#!/usr/bin/env bash
# Queue runner on one node: runs QUEUE/*.sh one at a time, oldest name first; an entry is read when it starts, so the
# queue can be edited while the runner works. Entry X.sh becomes X.run, its output X.log, its exit code X.rc. The runner
# exits (and the job with it, freeing the node) when the queue has stayed empty for IDLE_EXIT s, or on QUEUE/STOP
# (renamed to STOP.done when seen).
#   runner.sh QUEUE
set -uo pipefail
Q=${1:?queue dir}; IDLE_EXIT=${IDLE_EXIT:-300}
mkdir -p "$Q"
echo "runner job ${SLURM_JOB_ID:-} on $(hostname -s) since $(date -u +%FT%TZ)" > "$Q/RUNNER"
idle_since=$(date +%s)
while true; do
    ls "$Q" > /dev/null   # refresh the NFS directory cache
    if [[ -e "$Q/STOP" ]]; then mv -f "$Q/STOP" "$Q/STOP.done"; break; fi
    next=$(ls "$Q"/*.sh 2>/dev/null | sort | head -1)
    if [[ -z "$next" ]]; then
        if (( $(date +%s) - idle_since > IDLE_EXIT )); then
            echo "queue empty for ${IDLE_EXIT}s, exiting $(date -u +%FT%TZ)" >> "$Q/RUNNER"; break
        fi
        sleep 15; continue
    fi
    id=${next%.sh}
    mv "$next" "$id.run" || continue
    echo "$(date -u +%FT%TZ) start $(basename "$id")" >> "$Q/RUNNER"
    bash "$id.run" > "$id.log" 2>&1; echo $? > "$id.rc"
    echo "$(date -u +%FT%TZ) end $(basename "$id") rc=$(cat "$id.rc")" >> "$Q/RUNNER"
    idle_since=$(date +%s)
done
echo "runner stopped $(date -u +%FT%TZ)" >> "$Q/RUNNER"
