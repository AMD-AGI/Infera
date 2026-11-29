#!/usr/bin/env bash
# Wait until node_bench.sh wrote "done", then run_aus.sh with the given env (same as chain_next.sh).
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
name=$1; shift
until grep -q "== .* done" $W/logs/node-bench-n04-29.txt 2>/dev/null; do sleep 20; done
srun --jobid=37014 --overlap -w smci355-ccs-aus-n04-29 -N1 env "$@" RUN=$name bash $W/scripts/run_aus.sh > $W/logs/$name.out 2>&1
