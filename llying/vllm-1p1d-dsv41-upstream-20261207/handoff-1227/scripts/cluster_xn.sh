#!/usr/bin/env bash
# cluster_xn.sh (12-10, P8D8 M1) = scripts/cluster.cr.sh for TWO crusoe nodes: prefill leg + etcd + UMBP + router on node A
# (XN_NODE_A, where this runs), decode leg on node B (XN_NODE_B). Same interface: up | smoke | accuracy | golden | block |
# agentx CONC... | down. The kit already supports PREFILL_NODE != DECODE_NODE (up.sh starts a container per node and runs
# every remote step through common.sh on() = $SSH_CMD NODE "CMD"); spur nodes have no ssh, so SSH_CMD is
# scripts/xn_on.sh (srun -w NODE --overlap inside this job). No kit file is changed.
# Cross-node RDMA (M0, job 402294, LOG 12-10 04:51): the ionic fabric is rail-only (A ionic_i reaches only B ionic_i).
# Mooncake connects every P rank to every D rank only with a per-GPU NIC map on BOTH legs (topology json cuda:i -> ionic_<GPU>,
# kit leg.sh:99-109 with RDMA_GPU_NICS = ionic_0..7) + every NIC in device_name (RDMA_IB_DEVICES) +
# MC_ENABLE_DEST_DEVICE_AFFINITY=1 ("rail-destaff": 8/8, 22.9-26.1 GB/s; without it 1/8). MC_IB_TC=104 (traffic class 104,
# the AMD MI355X fabric's setting) raised ib_write_bw from 13-30 to 29-37 GB/s; XN_MC_TC= (empty) drops it. The
# single-node "one loopback NIC for everything" (cluster.cr.sh:20-22) does not apply across nodes.
#   Required: XN_NODE_A XN_NODE_B XN_IP_A XN_IP_B XN_BIN (dir holding the run's copy of xn_on.sh) PREFILL_GPUS DECODE_GPUS.
set -euo pipefail
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/env.sh
: "${XN_NODE_A:?}" "${XN_NODE_B:?}" "${XN_IP_A:?}" "${XN_IP_B:?}" "${XN_BIN:?}"
export PREFILL_NODE=$XN_NODE_A DECODE_NODE=$XN_NODE_B PREFILL_IP=$XN_IP_A DECODE_IP=$XN_IP_B
export SSH_CMD="bash $XN_BIN/xn_on.sh"
export KIT_DIR="$KIT"
export PREFILL_GPUS="${PREFILL_GPUS:?}" DECODE_GPUS="${DECODE_GPUS:?}"
export INFERA_IMAGE="${INFERA_IMAGE:-$IMAGE}"
export MODEL_MOUNT MODEL TOKENIZER="${TOKENIZER:-$MODEL}"
export LOG_DIR="${LOG_DIR:-/tmp/dsv41_pd}"
export MR_MODE=gem
echo "[cluster.xn] A=$PREFILL_NODE ($PREFILL_IP) P GPUs $PREFILL_GPUS | B=$DECODE_NODE ($DECODE_IP) D GPUs $DECODE_GPUS | amdgpu $(cat /sys/module/amdgpu/version 2>/dev/null) MR_MODE=$MR_MODE" >&2
XN_NICS="${XN_NICS:-ionic_0,ionic_1,ionic_2,ionic_3,ionic_4,ionic_5,ionic_6,ionic_7}"
export RDMA_IB_DEVICES="${RDMA_IB_DEVICES:-$XN_NICS}"
export RDMA_GPU_NICS="${RDMA_GPU_NICS:-$XN_NICS}"
export MC_GID_INDEX="${MC_GID_INDEX:-1}"
XN_MC_TC="${XN_MC_TC-104}"
export MC_ENV_EXTRA="${MC_ENV_EXTRA:-MC_IB_TIMEOUT=18 MC_ENABLE_DEST_DEVICE_AFFINITY=1${XN_MC_TC:+ MC_IB_TC=$XN_MC_TC}}"
export UMBP="${UMBP:-1}" UMBP_GB="${UMBP_GB:-449}" UMBP_MODE="${UMBP_MODE:-standalone}"
export ETCD_PORT="${ETCD_PORT:-22379}" ROUTER_PORT="${ROUTER_PORT:-28700}"
export PREFILL_PORT="${PREFILL_PORT:-31300}" DECODE_PORT="${DECODE_PORT:-31301}"
export INFERENCEX_DIR AGENTX_HF_HOME="${AGENTX_HF_HOME:-$HFC}" AGENTX_RUNTIME_DIR="${AGENTX_RUNTIME_DIR:-$NODE_CACHE/agentx-runtime}"
export WARMUP_GRACE="${WARMUP_GRACE:-3600}"
# The decode hang watch runs on node B and is started by pipeline_xn.sh (it must docker-exec B's container), not here.
exec bash "$KIT/cluster/run.sh" "$@"
