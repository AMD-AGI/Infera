#!/usr/bin/env bash
# run_aus.sh with a hard time limit (PIPE_TIMEOUT seconds) so a held job that is about to end never leaves our
# containers on the node: the pipeline is killed at the limit and our containers are removed either way.
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
cd "$W" && source scripts/env.sh
docker ps -a --format '{{.Names}}' | grep -E '^lyl-dsv41' | xargs -r docker rm -f > /dev/null 2>&1; rm -rf /dev/shm/lyl-dsv41-umbp
export PREFILL_GPUS=${PREFILL_GPUS:-0,1} DECODE_GPUS=${DECODE_GPUS:-4,5} AX_RETRY_S=${AX_RETRY_S:-99999}
echo "== $(ts) $(hostname -s) ARM=$ARM CONC=$CONC GATE=$GATE FAST=${FAST:-0} timeout ${PIPE_TIMEOUT:?}s"
timeout -k 30 "$PIPE_TIMEOUT" bash scripts/pipeline_aus.sh; rc=$?
docker ps -a --format '{{.Names}}' | grep -E '^lyl-dsv41' | xargs -r docker rm -f > /dev/null 2>&1; rm -rf /dev/shm/lyl-dsv41-umbp
echo "== $(ts) pipeline rc=$rc"
