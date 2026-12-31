#!/usr/bin/env bash
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# what: bring up the whole 1P1D deployment — containers, etcd, UMBP, both PD legs, router.
# why : one command from the wrapper. The router pairs the two legs out of etcd, so there is
#       no static worker list to keep in sync.
# how : DO NOT run this directly — run it through cluster/<your-cluster>.sh, which supplies every
#       site-specific value. Reaches each node via `on` (local, or $SSH_CMD for a remote node).
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$DIR/../common.sh"

require_env PREFILL_NODE; require_env DECODE_NODE
require_env PREFILL_IP;   require_env DECODE_IP
require_env KIT_DIR "path to this kit, identical on both nodes"
require_env INFERA_IMAGE; require_env MODEL; require_env MODEL_MOUNT
require_env PREFILL_GPUS; require_env DECODE_GPUS
require_env MR_MODE; require_env RDMA_IB_DEVICES; require_env MC_GID_INDEX
ENGINE_READY_TIMEOUT="${READY_TIMEOUT:-3600}"

# The env every remote invocation needs. Kept in one string so the two legs cannot drift; every value is shell-quoted
# (env_q), because `on` hands the string to another shell that parses it again.
# shellcheck disable=SC2034  # ETCD_IP: read through env_q
TOKENIZER="${TOKENIZER:-$MODEL}" ETCD_IP=$PREFILL_IP READY_TIMEOUT=$ENGINE_READY_TIMEOUT
COMMON_ENV=$(env_q CTR KIT_OWNER KIT_DIR INFERA_IMAGE MODEL MODEL_MOUNT SERVED TOKENIZER ETCD_IP ETCD_PORT \
  ROUTER_PORT PREFILL_PORT DECODE_PORT LOG_DIR UMBP_DIR MR_MODE RDMA_IB_DEVICES MC_GID_INDEX RDMA_GPU_NICS MC_ENV_EXTRA \
  READY_TIMEOUT GMU D_PSI GOLDEN_AL EXTRA_ENGINE_ARGS ARM_FILE CTR_MOUNT_EXTRA RECIPE SPEC_K DMOE_MAP PORT_SHIFT THP_DISABLE)

log "=== 1/5 containers ==="
nodes=("$PREFILL_NODE"); [ "$DECODE_NODE" != "$PREFILL_NODE" ] && nodes+=("$DECODE_NODE")
for h in "${nodes[@]}"; do
  on "$h" "$COMMON_ENV bash -c 'source $KIT_DIR/common.sh; start_container'"
done

log "=== 2/5 etcd (prefill node) ==="
on "$PREFILL_NODE" "$COMMON_ENV bash -c 'source $KIT_DIR/common.sh; start_etcd $PREFILL_IP'"

log "=== 3/5 UMBP host-DRAM KV store (prefill node) ==="
if [ "${UMBP:-1}" = "1" ] && [ "${UMBP_MODE:-standalone}" = "embedded" ]; then
  log "UMBP embedded: each prefill DP rank keeps its own ${UMBP_GB:-449} GB / ranks DRAM pool in-process"
elif [ "${UMBP:-1}" = "1" ]; then
  # A GEM prefill KV cache is mapped by the server through the GEM allocator's IPC hooks.
  # UMBP_PRELOAD_EXTRA: more libraries (paths inside the container, colon-separated) preloaded into the server.
  preload=""; [ "${PREFILL_MR_MODE:-$MR_MODE}" = gem ] && preload=/usr/local/lib/libhip_gem_alloc.so
  [ -n "${UMBP_PRELOAD_EXTRA:-}" ] && preload="${preload:+$preload:}$UMBP_PRELOAD_EXTRA"
  on "$PREFILL_NODE" "$COMMON_ENV $(env_q "${UMBP_KNOBS[@]}") UMBP_GB=${UMBP_GB:-449} UMBP_GPUS=$PREFILL_GPUS \
    ${preload:+UMBP_PRELOAD=$preload} bash -c 'source $KIT_DIR/common.sh; start_umbp'"
else
  log "UMBP=0: prefill keeps only its GPU prefix cache"
fi

log "=== 4/5 legs ==="
# Launch both legs before waiting on either: they load the weights concurrently, and
# serialising the waits doubles the bring-up for no reason.
# PREFILL_/DECODE_ MR_MODE and GMU override the shared values per leg (later assignments win).
on "$PREFILL_NODE" "$COMMON_ENV ROLE=prefill MY_IP=$PREFILL_IP GPUS=$PREFILL_GPUS UMBP=${UMBP:-1} \
  UMBP_MODE=${UMBP_MODE:-standalone} UMBP_GB=${UMBP_GB:-449} \
  ${PREFILL_MR_MODE:+MR_MODE=$PREFILL_MR_MODE} ${PREFILL_GMU:+GMU=$PREFILL_GMU} bash $KIT_DIR/engine/leg.sh"
on "$DECODE_NODE" "$COMMON_ENV ROLE=decode MY_IP=$DECODE_IP GPUS=$DECODE_GPUS SPEC_MODE=${SPEC_MODE:-block} \
  ${DECODE_MR_MODE:+MR_MODE=$DECODE_MR_MODE} ${DECODE_GMU:+GMU=$DECODE_GMU} bash $KIT_DIR/engine/leg.sh"

# Poll /health from INSIDE each node's container (common.sh wait_leg); never grep a log for a ready line.
log "waiting for both legs (cold start is minutes: weights, Engram tables, CUDA-graph capture)"
wait_leg "$PREFILL_NODE" "$PREFILL_IP" "$PREFILL_PORT" prefill & wp=$!
wait_leg "$DECODE_NODE" "$DECODE_IP" "$DECODE_PORT" decode & wd=$!
# Whichever leg fails first ends `up` (wait_leg has said which and why), and the other leg's wait goes with it instead
# of polling and printing on after `up` has failed.
trap 'kill "$wp" "$wd" 2>/dev/null' EXIT
for _ in 1 2; do
  wait -n || die "a leg never became ready (logs: $LOG_DIR/prefill.log, $LOG_DIR/decode.log)"
done
trap - EXIT

log "=== 5/5 router (prefill node) ==="
# Last: it registers the workers it finds in etcd, so its first health check already reflects a
# paired deployment.
on "$PREFILL_NODE" "$COMMON_ENV $(env_q "${ROUTER_KNOBS[@]}") bash -c 'source $KIT_DIR/common.sh; start_router $PREFILL_IP'"

log "up. endpoint: http://$PREFILL_IP:$ROUTER_PORT   logs: $LOG_DIR"
log "verify with:  bash cluster/<your-cluster>.sh smoke"
