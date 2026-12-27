#!/usr/bin/env bash
# watch.sh: login-node watcher for the Monitor tool (one stdout line per event). Emits
#  - key pipeline / queue lines of logs/summary.log (START / END / results / failures),
#  - job state changes of our lyl-dsv41-q-* jobs,
#  - STALL: a running queue job whose summary.log has had no new line for STALL_MIN (60) minutes,
#  - IDLE: no lyl-dsv41-q-* job running or pending (nothing scheduled -> I must queue the next round),
#  - QUEUE-LOW: a running queue with no pending entry left (its job ends after the current entry).
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up; L=$W/logs; STALL_MIN=${STALL_MIN:-110}
cd "$L" || exit 1
# Poll summary.log by line count (tail -F on NFS missed appends on 12-02 17:41).
PAT="steady window|START|END|FAIL|NOT |INVALID|died|AgentX c[0-9]+ rc|RESULT|stall watch|gate passed|ending|RPC call to [a-z_]+ timed out|engram:"
seen=$(wc -l < summary.log)
prev=""; idle_said=0; declare -A low_said
while true; do
    n=$(wc -l < summary.log)
    if (( n > seen )); then sed -n "$((seen + 1)),${n}p" summary.log | grep -E "$PAT" | cut -c1-600; seen=$n; fi
    cur=$(squeue -u liyingli -h -o "%i %j %T %N %r" 2>/dev/null | grep dsv41-q | sort)
    [[ "$cur" != "$prev" ]] && { echo "SQUEUE: $(echo "$cur" | tr '\n' ';')"; prev=$cur; }
    if [[ -z "$cur" ]]; then ((idle_said)) || echo "IDLE: no lyl-dsv41-q job running or pending"; idle_said=1; else idle_said=0; fi
    if grep -q RUNNING <<<"$cur"; then
        age=$(( ( $(date +%s) - $(stat -c %Y summary.log) ) / 60 ))
        (( age >= STALL_MIN && age % 30 == 0 )) && echo "STALL: summary.log silent for $age min while a queue job runs"
    fi
    for q in $(grep RUNNING <<<"$cur" | awk '{print $2}' | sed 's/lyl-dsv41-q-//'); do
        n=$(ls "$W/queue/$q"/[0-9]*.sh 2>/dev/null | wc -l)
        if (( n == 0 )); then [[ -z "${low_said[$q]:-}" ]] && echo "QUEUE-LOW: queue $q has no pending entry (running its last one)"; low_said[$q]=1; else unset "low_said[$q]"; fi
    done
    sleep 30
done
