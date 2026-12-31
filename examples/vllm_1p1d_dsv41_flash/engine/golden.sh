#!/usr/bin/env bash
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# what: switch the decode leg between real DSpark verification and InferenceX's golden acceptance.
#         golden.sh golden   restart decode with synthetic acceptance at GOLDEN_AL (default: SPEC_K's, see leg.sh)
#         golden.sh block    restart decode with real (block) rejection sampling
# why : AgentX scores throughput at a fixed acceptance length (golden_al_distribution: DeepSeek-V4.1-
#       Flash, DSpark thinking_on, K=2: 2.43 ... K=5: 3.51) so a benchmark-tuned draft cannot inflate the result.
#       Synthetic acceptance commits drafted tokens WITHOUT checking them against the target, so any
#       correctness run (smoke, accuracy) must use block — it would score near zero under golden.
# how : only the decode leg restarts; prefill, UMBP and etcd stay up. Run with no traffic in flight:
#       a pull pending on the old decode is only abandoned after VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$DIR/../common.sh"
MODE="${1:?usage: golden.sh golden|block}"
case "$MODE" in golden|block) ;; *) die "usage: golden.sh golden|block" ;; esac
require_env DECODE_NODE; require_env DECODE_IP; require_env PREFILL_NODE; require_env PREFILL_IP
require_env KIT_DIR; require_env DECODE_GPUS

on "$DECODE_NODE" "CTR=$CTR bash -c 'source $KIT_DIR/common.sh; reap_leg $DECODE_PORT'"
# -T: the log takes the new name itself: a link planted there is replaced, not followed, and a directory planted
# there fails the mv instead of receiving the log.
[ -f "$LOG_DIR/decode.log" ] && mv -fT "$LOG_DIR/decode.log" "$LOG_DIR/decode-$(date -u +%H%M%S).log"
# The decode leg's env as up.sh passes it (shell-quoted: `on` parses the string again), with the decode overrides.
# shellcheck disable=SC2034  # ETCD_IP, GMU: read through env_q
ETCD_IP=$PREFILL_IP READY_TIMEOUT=${READY_TIMEOUT:-3600} MR_MODE=${DECODE_MR_MODE:-$MR_MODE}
# shellcheck disable=SC2034
if [ -n "${DECODE_GMU:-}" ]; then GMU=$DECODE_GMU; fi
on "$DECODE_NODE" "$(env_q CTR INFERA_IMAGE MODEL MODEL_MOUNT SERVED ETCD_IP ETCD_PORT DECODE_PORT LOG_DIR UMBP_DIR \
  MR_MODE RDMA_IB_DEVICES MC_GID_INDEX RDMA_GPU_NICS MC_ENV_EXTRA READY_TIMEOUT ARM_FILE RECIPE SPEC_K DMOE_MAP GMU D_PSI \
  GOLDEN_AL EXTRA_ENGINE_ARGS PORT_SHIFT THP_DISABLE) ROLE=decode MY_IP=$DECODE_IP GPUS=$DECODE_GPUS SPEC_MODE=$MODE \
  bash $KIT_DIR/engine/leg.sh"
wait_leg "$DECODE_NODE" "$DECODE_IP" "$DECODE_PORT" decode || die "decode leg did not come back ($LOG_DIR/decode.log)"
log "decode serving with spec=$MODE: $(grep -aoE "'rejection_sample_method': '[a-z]+'|synthetic_acceptance_length[^,}]*" "$LOG_DIR/decode.log" | head -2 | tr '\n' ' ')"
# The router drops a worker whose registration lapsed while it was down; restart it so its
# first view is the re-registered decode.
TOKENIZER="${TOKENIZER:-$MODEL}"
on "$PREFILL_NODE" "$(env_q CTR ETCD_PORT ROUTER_PORT LOG_DIR TOKENIZER "${ROUTER_KNOBS[@]}") \
  bash -c 'source $KIT_DIR/common.sh; start_router $PREFILL_IP'"
