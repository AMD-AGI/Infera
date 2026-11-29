#!/bin/bash
# multi_watch2.sh = multi_watch.sh without the "run [AB] pipeline rc" event (it always trails the AgentX rc line by ~20 s and
# re-triggered fresh watchers armed in between); job end is still caught by the queue check.
# multi_watch.sh JOB:RUN [JOB:RUN ...]: one background waiter for several jobs (HANDOFF 12). Exits on the first event:
# a crash capture (LOG_DIR/abrt/*.txt), a "Fatal Python error" / "corrupted" line in decode.log, "engine died", a new
# "AgentX c704 rc" / "run [AB] pipeline rc" line, or a job leaving the queue. Prints which job and what.
W=/home/liyingli/bench_agentx/vllm-dsv41-crusoe-20261123; cd "$W" || exit 1
declare -A base
for jr in "$@"; do j=${jr%%:*}; base[$j]=$(cat logs/job-$j-pipeline*.log logs/job-$j.out 2>/dev/null | grep -cE 'engine died|AgentX c704 rc'); done
while sleep 30; do
  for jr in "$@"; do
    j=${jr%%:*} r=${jr#*:}; D=logs/$r
    ev=""
    ls $D/abrt/*.txt >/dev/null 2>&1 && ev="crash capture: $(ls $D/abrt/)"
    [ -z "$ev" ] && cat $D/decode.log $D/ax-try*/decode.log 2>/dev/null | grep -aq 'corrupted\|Fatal Python error' && ev="crash line in decode.log"
    n=$(cat logs/job-$j-pipeline*.log logs/job-$j.out 2>/dev/null | grep -cE 'engine died|AgentX c704 rc')
    [ -z "$ev" ] && (( n > ${base[$j]} )) && ev="$(cat logs/job-$j-pipeline*.log logs/job-$j.out 2>/dev/null | grep -E 'engine died|AgentX c704 rc' | tail -1 | cut -c1-260)"
    [ -z "$ev" ] && ! squeue -h -j $j | grep -q . && ev="job left the queue: $(sacct -j $j -n -o state | head -1)"
    if [ -n "$ev" ]; then echo "$(date -u +%H:%M) job $j ($r): $ev"; exit 0; fi
  done
done
