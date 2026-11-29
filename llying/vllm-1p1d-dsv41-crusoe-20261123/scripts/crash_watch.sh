#!/bin/bash
# crash_watch.sh JOBID RUN: wake on a crash capture (LOG_DIR/abrt/*.txt), engine death, AgentX warm-up passing, or job end.
# Also reads back decode's LD_PRELOAD / DEBUG_HIP_* once the stack is up and starts graph_exec_probe.sh.
JOB=$1 RUN=$2; W=/home/liyingli/bench_agentx/vllm-dsv41-crusoe-20261123; cd "$W" || exit 1; D=logs/$RUN; L=logs/job-$JOB-pipeline.log
until grep -q 'up in' "$L" 2>/dev/null; do sleep 20; squeue -h -j "$JOB" | grep -q . || { echo "job $JOB ended before up: $(sacct -j $JOB -n -o state | head -1) $(tail -1 logs/job-$JOB.out)"; exit 1; }; done
echo "$RUN up; decode env: $(grep -oE 'LD_PRELOAD=[^ ]*|DEBUG_HIP_[A-Z_]*=[0-9]|ABRT_BT_DIR=[^ ]*' $D/decode.cmd | tr '\n' ' ')"
bash scripts/graph_exec_probe.sh "$JOB" "$D" 20 > "$D/graph-exec-probe.log" 2>&1 &
until ls $D/abrt/*.txt >/dev/null 2>&1 || grep -qE 'engine died|AgentX c704 rc' "$L" || grep -aqs 'Phase profiling' "$D/agentx-c704/runner.log" || ! squeue -h -j "$JOB" | grep -q .; do sleep 20; done
sleep 20; date -u +%H:%M
ls $D/abrt/ 2>/dev/null; grep -E 'engine died|AgentX c704 rc' "$L" | cut -c1-220
grep -a 'Phase warmup progress' $D/agentx-c704/runner.log 2>/dev/null | tail -1 | cut -c1-140; grep -a 'Phase profiling' $D/agentx-c704/runner.log 2>/dev/null | head -1 | cut -c1-60
echo "probe: $(cat $D/graph-exec-probe.log 2>/dev/null)"; echo "job: $(sacct -j $JOB -n -o state | head -1)"
