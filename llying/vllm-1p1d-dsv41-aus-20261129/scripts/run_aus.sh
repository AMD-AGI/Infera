#!/usr/bin/env bash
# One round on a held AUS node (srun --overlap into the held job): remove our leftover containers, then
# pipeline_aus.sh with ARM and the run env. P on GPUs 0,1 and D on 4,5 (one leg per socket).
#   ARM=arms/<x>.sh CONC=768 GATE=0|1 [any pipeline_aus.sh / cluster.aus.sh var] bash run_aus.sh
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
cd "$W" && source scripts/env.sh
docker ps -a --format '{{.Names}}' | grep -E '^lyl-dsv41' | xargs -r docker rm -f > /dev/null 2>&1
rm -rf /dev/shm/lyl-dsv41-umbp
export PREFILL_GPUS=${PREFILL_GPUS:-0,1} DECODE_GPUS=${DECODE_GPUS:-4,5} AX_RETRY_S=${AX_RETRY_S:-0}
echo "== $(ts) $(hostname -s) ARM=$ARM CONC=$CONC GATE=$GATE SESSION_AFFINITY=${SESSION_AFFINITY:-prefill} UMBP=${UMBP:-1} EXTRA_INSTR=${EXTRA_INSTR:-}"
bash scripts/pipeline_aus.sh
rc=$?
docker ps -a --format '{{.Names}}' | grep -E '^lyl-dsv41' | xargs -r docker rm -f > /dev/null 2>&1
rm -rf /dev/shm/lyl-dsv41-umbp
echo "== $(ts) pipeline rc=$rc"
