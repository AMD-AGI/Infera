#!/usr/bin/env bash
# AUS wrapper (smci355-ccs-aus MI355X, amdgpu 6.19.14, 8x ionic 400G): the kit's cluster.gem.sh values as the AUS
# baseline runs used them (11-20..23: all 8 ionic rails, GID 1), plus the crusoe wrapper's extras (ports off the
# defaults, MC_IB_TIMEOUT, 3600 s warmup grace, passive decode hang watch).
set -euo pipefail
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/scripts/env.sh
export PREFILL_NODE="${PREFILL_NODE:-$(hostname -s)}"
export DECODE_NODE="${DECODE_NODE:-$PREFILL_NODE}"
export PREFILL_IP="${PREFILL_IP:-$(ip -4 -o addr show dev fenic 2>/dev/null | awk '{print $4}' | cut -d/ -f1)}"
export DECODE_IP="${DECODE_IP:-$PREFILL_IP}"
export KIT_DIR="$KIT"
export PREFILL_GPUS="${PREFILL_GPUS:-0,1}" DECODE_GPUS="${DECODE_GPUS:-4,5}"
export INFERA_IMAGE="${INFERA_IMAGE:-$IMAGE}"
export MODEL_MOUNT MODEL TOKENIZER="${TOKENIZER:-$MODEL}"
export LOG_DIR="${LOG_DIR:-/tmp/dsv41_pd}"
# amdgpu >= 6.19 -> GEM KV + dma-buf (the kit's cluster.gem.sh); 6.16 with peer memory -> peermem (cluster.peermem.sh).
# AUS nodes mix both. Our arms preload the GEM allocator in decode (_d_classic_abrt.inc): on a peermem node revisit that.
_v=$(cut -d. -f1,2 /sys/module/amdgpu/version 2>/dev/null)
if [ -z "${MR_MODE:-}" ]; then
  if [ "$(printf '%s\n6.19\n' "$_v" | sort -V | head -1)" = "6.19" ]; then export MR_MODE=gem; else export MR_MODE=peermem; fi
fi
echo "[cluster.aus] amdgpu $_v -> MR_MODE=$MR_MODE" >&2
export RDMA_IB_DEVICES="${RDMA_IB_DEVICES:-ionic_0,ionic_1,ionic_2,ionic_3,ionic_4,ionic_5,ionic_6,ionic_7}"
export RDMA_GPU_NICS="${RDMA_GPU_NICS:-$RDMA_IB_DEVICES}"
export MC_GID_INDEX="${MC_GID_INDEX:-1}"
export MC_ENV_EXTRA="${MC_ENV_EXTRA:-MC_IB_TIMEOUT=18}"
export UMBP="${UMBP:-1}" UMBP_GB="${UMBP_GB:-449}" UMBP_MODE="${UMBP_MODE:-standalone}"
export ETCD_PORT="${ETCD_PORT:-22379}" ROUTER_PORT="${ROUTER_PORT:-28700}"
export PREFILL_PORT="${PREFILL_PORT:-31300}" DECODE_PORT="${DECODE_PORT:-31301}"
export INFERENCEX_DIR AGENTX_HF_HOME="${AGENTX_HF_HOME:-$HFC}" AGENTX_RUNTIME_DIR="${AGENTX_RUNTIME_DIR:-$NODE_CACHE/agentx-runtime}"
export WARMUP_GRACE="${WARMUP_GRACE:-3600}"
if [ "${1:-}" = agentx ] && [ "${HANG_WATCH:-1}" = 1 ]; then
  nohup bash "$KIT/engine/hang_watch.sh" "$LOG_DIR" "${CTR:-dsv41_pd}" "$DECODE_PORT" > "$LOG_DIR/hang-watch.log" 2>&1 &
fi
exec bash "$KIT/cluster/run.sh" "$@"
