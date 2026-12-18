#!/usr/bin/env bash
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# One InferenceX AgentX point (agentic-coding trace replay) against the running
# service, with InferenceX's own client and scoring at INFERENCEX_REF:
# `python3 -m infx.bench agentic` (agentx-harness, seed 42, WARMUP_PER_LANE
# warmup requests per lane, DURATION seconds, failed-request limit 10%), then its
# aggregation. Runs from a client container of the same image at concurrency
# CONC. Throughput is per GPU over all 8 GPUs (4 prefill + 4 decode). Output:
# <run>/agentx/agentx_conc<CONC>.json, score.txt (InferenceX's headline lines),
# the AIPerf exports and runtime.env.
#
# The reference numbers used a deployment started with SIM_ACCEPT_LEN=3.33
# (MTP_N=4), freshly for every point, and the defaults below.
#
# Usage: bash engine/agentx/agentx.sh      (DURATION=3600; FAST=1: InferenceX's
#        1200 s fast mode, a bring-up check only, never a score)
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../common.sh
source "$KIT/engine/common.sh"
load_run
inferencex_checkout
[[ -n "$SIM_ACCEPT_LEN" ]] ||
    echo "warning: real MTP acceptance; InferenceX scores AgentX with SIM_ACCEPT_LEN=$(golden_al "$MTP_N")" >&2

out="$RUN_DIR/agentx"
cache="$WORK_DIR/cache/agentx"
mkdir -p "$out/tmp" "$cache"
metrics="$ROUTER_URL/metrics,http://$NODE_IP:$PREFILL_PORT/metrics,http://$NODE_IP:$DECODE_PORT/metrics"

cat >"$out/runtime.env" <<EOF
MODEL=$MODEL
TOKENIZER=$MODEL
SERVED_MODEL_NAME=$SERVED_MODEL
MODEL_PREFIX=glm5.2
FRAMEWORK=vllm
PRECISION=fp4
IMAGE=$IMAGE
RUNNER_TYPE=mi355x
PREFILL_HARDWARE=mi355x
DECODE_HARDWARE=mi355x
CONC=$CONC
DURATION=${DURATION:-3600}
AIPERF_EXPERIMENTAL_FAST=${FAST:-0}
AIPERF_SERVER_URL=$ROUTER_URL
AIPERF_SERVER_METRICS_URLS=$metrics
AIPERF_REQUIRED_SERVER_METRIC_PREFIX=vllm:
AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true
AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=false
AIPERF_USE_DYNAMO_CONV_AWARE_ROUTING=false
AIPERF_DYNAMO_SESSION_TIMEOUT_SECONDS=0
IS_AGENTIC=1
SCENARIO_TYPE=agentic-coding
EVAL_ONLY=false
# InferenceX counts a PD deployment's GPUs (prefill + decode workers) only in
# its multinode mode, so a PD shape sets it even on one node.
IS_MULTINODE=true
DISAGG=true
ENABLE_AGENTX_POWER=0
REQUIRE_POWER=0
PREFILL_NUM_WORKERS=1
PREFILL_TP=1
PREFILL_PP_SIZE=4
PREFILL_EP=1
PREFILL_DP_ATTN=false
PREFILL_GPUS_PER_WORKER=4
DECODE_NUM_WORKERS=1
DECODE_TP=4
DECODE_EP=1
DECODE_DP_ATTN=true
DECODE_GPUS_PER_WORKER=4
SPEC_DECODING=mtp
SIMULATE_ACC_LEN=${SIM_ACCEPT_LEN:-$(golden_al "$MTP_N")}
KV_OFFLOADING=dram
KV_OFFLOAD_BACKEND=vllm-native
KV_OFFLOAD_BACKEND_METADATA={"name":"vllm-native"}
KV_P2P_TRANSFER=mooncake
TOTAL_CPU_DRAM_GB=$(awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo)
RESULT_DIR=$out
RESULT_FILENAME=agentx_conc$CONC
AGENTIC_OUTPUT_DIR=$out
HOME=/cache
XDG_CACHE_HOME=/cache/xdg
HF_HOME=/cache/hf
UV_CACHE_DIR=/cache/uv
TMPDIR=/ax-tmp
PYTHONSAFEPATH=1
PYTHONPATH=$IX/inferencex-e2e
EOF

echo "===== AgentX C$CONC ($([[ "${FAST:-0}" == 1 ]] && echo fast || echo "${DURATION:-3600} s")) via $ROUTER_URL ====="
# TMPDIR stays short: AIPerf's Unix socket paths must fit in 107 bytes.
rc=0
docker run --name "$CTR-agentx" --rm --network host --ipc host --shm-size 32g --user "$(id -u):$(id -g)" \
    -v "$IX:$IX:ro" -v "$MODEL:$MODEL:ro" -v "$out:$out" -v "$cache:/cache" -v "$out/tmp:/ax-tmp" \
    --env-file "$out/runtime.env" -w "$IX/inferencex-e2e" --entrypoint python3 "$IMAGE" -m infx.bench agentic \
    >"$out/runner.log" 2>&1 || rc=$?
grep -a -E 'Throughput per GPU|cache hit rate|GPU KV cache usage|Interactivity|TTFT|ITL|Total requests|error rate' \
    "$out/runner.log" | sed 's/^ *//' | tee "$out/score.txt"
echo "AgentX rc=$rc (log: $out/runner.log)"
exit "$rc"
