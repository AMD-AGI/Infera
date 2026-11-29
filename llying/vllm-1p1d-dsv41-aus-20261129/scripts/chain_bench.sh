#!/usr/bin/env bash
# Wait for the previous round's "pipeline rc", then run node_bench.sh on n04-29.
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
until grep -q "pipeline rc" "$1" 2>/dev/null; do sleep 30; done; sleep 10
srun --jobid=37014 --overlap -w smci355-ccs-aus-n04-29 -N1 bash $W/scripts/node_bench.sh $W/logs/node-bench-n04-29.txt
