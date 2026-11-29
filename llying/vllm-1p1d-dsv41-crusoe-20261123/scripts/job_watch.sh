#!/bin/bash
# job_watch.sh JOBID RUN_PREFIX: one waiter per hang-test job (HANDOFF 11). Waits for the stack, then runs hang_bt.sh and
# graph_exec_probe.sh in the background, and exits (printing the verdict lines) on AgentX rc / engine death / FAILED / job end.
JOB=$1 PFX=$2; W=/home/liyingli/bench_agentx/vllm-dsv41-crusoe-20261123; cd "$W" || exit 1
L=logs/job-$JOB-pipeline.log
until grep -q 'up in' "$L" 2>/dev/null; do sleep 20; squeue -h -j "$JOB" | grep -q . || { echo "job $JOB ended before up: $(tail -2 logs/job-$JOB.out)"; exit 1; }; done
RUN=$(grep -o "$PFX-[0-9T]*" "$L" | head -1); echo "RUN=$RUN env: $(grep -o 'DEBUG_HIP_[A-Z_]*=[0-9]' logs/$RUN/decode.cmd | tr '\n' ' ')"
bash scripts/hang_bt.sh "$JOB" "logs/$RUN" > "logs/$RUN/hang-bt-watch.log" 2>&1 &
bash scripts/graph_exec_probe.sh "$JOB" "logs/$RUN" 20 > "logs/$RUN/graph-exec-probe.log" 2>&1 &
until grep -qE 'AgentX c704 rc|engine died|FAILED|NOT STARTED' "$L" 2>/dev/null || grep -aqs 'Phase profiling' "logs/$RUN/agentx-c704/runner.log" || ! squeue -h -j "$JOB" | grep -q .; do sleep 30; done
sleep 5; date -u +%H:%M
grep -E 'AgentX c704 rc|engine died|FAILED|NOT STARTED' "$L" | cut -c1-300
grep -a 'Phase warmup progress' "logs/$RUN/agentx-c704/runner.log" | tail -1 | cut -c1-150
grep -a 'Phase profiling' "logs/$RUN/agentx-c704/runner.log" | head -1 | cut -c1-80
echo "probe: $(cat logs/$RUN/graph-exec-probe.log 2>/dev/null)"; echo "hang_bt: $(tail -2 logs/$RUN/hang-bt-watch.log 2>/dev/null | tr '\n' ' ')"
