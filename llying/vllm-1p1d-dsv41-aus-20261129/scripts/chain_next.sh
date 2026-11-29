#!/usr/bin/env bash
# chain_next.sh PREV_OUT NAME ENV...: wait until PREV_OUT records "pipeline rc", then run run_aus.sh on n04-29 with ENV.
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
prev=$1 name=$2; shift 2
until grep -q "pipeline rc" "$prev" 2>/dev/null; do sleep 30; done
sleep 20
srun --jobid=${JOBID:-37014} --overlap -w ${NODE:-smci355-ccs-aus-n04-29} -N1 env "$@" RUN=$name bash $W/scripts/run_aus.sh > $W/logs/$name.out 2>&1
