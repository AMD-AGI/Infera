#!/usr/bin/env bash
# run_aus2.sh: one round of one of two deployments sharing a held node (srun --overlap into the job).
#   STACK=1: CTR lyl-dsv41-pd,  UMBP_DIR /dev/shm/lyl-dsv41-umbp,  ports as before (etcd 22379, router 28700, P/D 31300/31301)
#   STACK=2: CTR lyl-dsv41-pd2, UMBP_DIR /dev/shm/lyl-dsv41-umbp2, etcd 23379, router 28800, P/D 31400/31401, PORT_SHIFT 100
# Only this stack's containers are removed (before and after). GPUs: PREFILL_GPUS / DECODE_GPUS must be set.
#   STACK=2 ARM=arms/<x>.sh CONC=768 GATE=0|1 PREFILL_GPUS=1,2 DECODE_GPUS=6,7 [...] bash run_aus2.sh
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
cd "$W" && source scripts/env.sh
case ${STACK:?STACK=1|2} in
  1) export CTR=lyl-dsv41-pd UMBP_DIR=/dev/shm/lyl-dsv41-umbp ETCD_PORT=22379 ROUTER_PORT=28700 PREFILL_PORT=31300 DECODE_PORT=31301 PORT_SHIFT=0 ;;
  2) export CTR=lyl-dsv41-pd2 UMBP_DIR=/dev/shm/lyl-dsv41-umbp2 ETCD_PORT=23379 ROUTER_PORT=28800 PREFILL_PORT=31400 DECODE_PORT=31401 PORT_SHIFT=100 ;;
  *) echo "STACK must be 1 or 2"; exit 1 ;;
esac
: "${PREFILL_GPUS:?}" "${DECODE_GPUS:?}"
export PREFILL_GPUS DECODE_GPUS AX_RETRY_S=${AX_RETRY_S:-99999}
rm_mine() { docker ps -a --format '{{.Names}}' | grep -E "^${CTR}(-etcd|-agentx.*)?$" | xargs -r docker rm -f > /dev/null 2>&1; rm -rf "$UMBP_DIR"; }
rm_mine
echo "== $(ts) $(hostname -s) STACK=$STACK CTR=$CTR ARM=$ARM CONC=$CONC GATE=$GATE GPUs P=$PREFILL_GPUS D=$DECODE_GPUS"
if [[ -n "${PIPE_TIMEOUT:-}" ]]; then timeout -k 30 "$PIPE_TIMEOUT" bash scripts/pipeline_aus2.sh; else bash scripts/pipeline_aus2.sh; fi
rc=$?
rm_mine
echo "== $(ts) pipeline rc=$rc"
