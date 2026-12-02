#!/usr/bin/env bash
# AgentX C152 (golden acceptance, 3600 s) A/B of a decode flag in the recipe: alternating runs on one node, each a
# fresh deployment. Runs whose score.txt exists are skipped (preemption requeues the job).  agentx_ab.sh "V1:tag1 V2:tag2 ..."
set -uo pipefail
W=/perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127
. $W/site/env.sh
export NODE=$(hostname -s)
IMG=infera-vllm:nightly-de7cf7f8-C1
mkdir -p $W/logs/agentx-ab
docker image inspect $IMG > /dev/null 2>&1 || bash $W/docker/build.sh series-C1.txt $IMG > $W/logs/agentx-ab/build-$(hostname -s).log 2>&1 || { echo "build failed"; exit 1; }
for item in $1; do
    v=${item%%:*} tag=${item#*:}
    [[ -s $W/results/$tag/score/agentx/score.txt ]] && grep -q "Throughput per GPU" $W/results/$tag/score/agentx/score.txt && { echo "$tag done"; continue; }
    STEPS=score CONC=152 bash $W/holder/item_kit.sh "$v" "$tag"
done
