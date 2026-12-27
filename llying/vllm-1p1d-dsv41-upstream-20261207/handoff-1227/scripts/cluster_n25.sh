#!/usr/bin/env bash
# crusoe wrapper (crsuse2-m2m-v3-* MI355X VMs, amdgpu-dkms 6.16.13 without peer memory, 8x Pensando ionic 400G) for the
# 12-02 continuation of the AUS work: the kit's cluster/cluster.crusoe.sh values (GEM KV, one loopback RDMA NIC for
# every GPU of both legs: ionic_k of the first decode GPU k, since ionic_i only reaches ionic_i and Mooncake cannot pick
# the destination NIC) with the AUS wrapper's env.sh paths and extras (MC_IB_TIMEOUT, 3600 s warmup grace, hang watch).
# Same interface as cluster.aus.sh: up | smoke | accuracy | golden | block | agentx CONC... | down
set -euo pipefail
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/env.sh
# cluster_n25.sh (12-25): cluster_ex.sh on the example kit on vLLM main 22b45754a (kit-n1225).
REPO=/shared_nfs/liyingli/vllm-pd-dpsk/kit-n1225 KIT=/shared_nfs/liyingli/vllm-pd-dpsk/kit-n1225/examples/vllm_1p1d_dsv41_flash
export PREFILL_NODE="${PREFILL_NODE:-$(hostname -s)}"
export DECODE_NODE="${DECODE_NODE:-$PREFILL_NODE}"
export PREFILL_IP="${PREFILL_IP:-$(ip -o -4 route get 8.8.8.8 | awk '{for (i = 1; i < NF; i++) if ($i == "src") print $(i + 1)}')}"
export DECODE_IP="${DECODE_IP:-$PREFILL_IP}"
export KIT_DIR="$KIT"
export PREFILL_GPUS="${PREFILL_GPUS:-0,1}" DECODE_GPUS="${DECODE_GPUS:-4,5}"
export INFERA_IMAGE="${INFERA_IMAGE:-$IMAGE}"
export MODEL_MOUNT MODEL TOKENIZER="${TOKENIZER:-$MODEL}"
export LOG_DIR="${LOG_DIR:-/tmp/dsv41_pd}"
export MR_MODE=gem
echo "[cluster.cr] amdgpu $(cat /sys/module/amdgpu/version 2>/dev/null) -> MR_MODE=$MR_MODE" >&2
LOOP_NIC="${LOOP_NIC:-ionic_${DECODE_GPUS%%,*}}"
export RDMA_IB_DEVICES="${RDMA_IB_DEVICES:-$LOOP_NIC}"
export RDMA_GPU_NICS="${RDMA_GPU_NICS:-$(printf "$LOOP_NIC,%.0s" 1 2 3 4 5 6 7 8 | sed 's/,$//')}"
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
