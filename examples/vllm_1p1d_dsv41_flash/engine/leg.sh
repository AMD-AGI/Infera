#!/usr/bin/env bash
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# what: launch ONE DeepSeek-V4.1-Flash PD leg (prefill|decode) through the infera vLLM wrapper.
# why : this is the real launcher. It carries the recipe — InferenceX's top MI355X vLLM point
#       (dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml, override_dp2_umbp_c384) split into a prefill
#       and a decode engine — and NOTHING site-specific: addresses, GPUs, NICs and the RDMA
#       registration mode come in as env vars from cluster/<your-cluster>.sh.
# how : runs ON the node, docker-execs into $CTR. Called by engine/up.sh and engine/golden.sh.
#
# Switches:
#   ROLE=prefill|decode
#   RECIPE=agentx|c384      agentx (default): the AgentX c1152 recipe below on top of the c384 point; c384: the
#                           InferenceX point alone (SPEC_K 5, one batch budget for both legs, no opt-in PR features).
#   SPEC_MODE=block|golden  DSpark verification. block = real rejection (correctness runs; always on
#                           prefill). golden = vLLM synthetic acceptance at GOLDEN_AL (the committed golden AL for
#                           SPEC_K) — the AgentX scoring contract, decode leg only.
#   UMBP=0|1                prefill: add UMBPStoreConnector (host-DRAM KV tier) next to Mooncake.
#   SPEC_K (2; c384: 5)     DSpark draft length on both legs. GOLDEN_AL defaults to InferenceX's committed golden AL for
#                           it (infx/golden_al_distribution, thinking_on: 2:2.43 3:2.90 4:3.26 5:3.51).
#   PORT_SHIFT (0)          added to the legs' fixed internal ports (DP RPC / master, VLLM_PORT, Mooncake bootstrap) so
#                           two deployments can share a host (with their own DEPLOYMENT name, see common.sh, and
#                           service ports).
#   MR_MODE=gem|peermem     how Mooncake registers VRAM; set by the wrapper, see cluster/README.md.
set -uo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$DIR/../common.sh"

ROLE="${ROLE:?ROLE=prefill|decode}"
require_env MY_IP "this node's data-plane IP (the one peers and the router can reach)"
require_env ETCD_IP "the node running etcd (by convention the prefill node)"
require_env MODEL "model directory, inside \$MODEL_MOUNT"
require_env GPUS "comma-separated GPU indices for this leg (DP ranks = number of GPUs)"
require_env MR_MODE "gem | peermem — read it off preflight_rdma.sh"
require_env RDMA_IB_DEVICES "comma-separated RDMA devices Mooncake may use, e.g. ionic_0,...,ionic_7"
require_env MC_GID_INDEX "the routable RoCE v2 GID index"

# ARM_FILE: an experiment's per-leg overrides, a bash file defining any of
#   P_ARGS_X / D_ARGS_X   arrays of vLLM args, appended last (a repeated flag overrides the recipe's)
#   P_ENV_X / D_ENV_X     arrays of K=V for the engine process
#   UMBP_EXTRA_JSON       members added to the UMBP connector's extra config, e.g. '"lazy_offload":true'
P_ARGS_X=() D_ARGS_X=() P_ENV_X=() D_ENV_X=() UMBP_EXTRA_JSON=""
if [ -n "${ARM_FILE:-}" ]; then
  [ -r "$ARM_FILE" ] || die "ARM_FILE $ARM_FILE is not readable"
  # shellcheck disable=SC1090
  source "$ARM_FILE"
fi

if [ "$ROLE" = "prefill" ]; then
  PORT="${PORT:-$PREFILL_PORT}"; LEG=0; KV_ROLE=kv_producer; SPEC_MODE=block
else
  PORT="${PORT:-$DECODE_PORT}"; LEG=1; KV_ROLE=kv_consumer; SPEC_MODE="${SPEC_MODE:-block}"
fi
RECIPE="${RECIPE:-agentx}"
case "$RECIPE" in
  agentx) SPEC_K="${SPEC_K:-2}"; [ "$ROLE" = prefill ] && GMU="${GMU:-0.93}" || GMU="${GMU:-0.945}"; D_PSI="${D_PSI:-2}" ;;
  c384) SPEC_K="${SPEC_K:-5}"; GMU="${GMU:-0.9}"; D_PSI="${D_PSI:-11}" ;;
  *) die "RECIPE must be agentx or c384, got '$RECIPE'" ;;
esac
case "$SPEC_K" in 2) GOLDEN_AL="${GOLDEN_AL:-2.43}" ;; 3) GOLDEN_AL="${GOLDEN_AL:-2.90}" ;;
                  4) GOLDEN_AL="${GOLDEN_AL:-3.26}" ;; *) GOLDEN_AL="${GOLDEN_AL:-3.51}" ;; esac
DP=$(( $(tr -cd , <<<"$GPUS" | wc -c) + 1 ))
LOG="$LOG_DIR/$ROLE.log"
# LOG_DIR is world-writable (common.sh kit_dir): each file this script writes there from the host goes through kit_file.
# Readiness is a /health probe of this port, so it must be free: a server already on it would pass for this leg.
port_busy "$MY_IP" "$PORT" && die "$MY_IP:$PORT already accepts connections (not this leg's); set ${ROLE^^}_PORT"

# ---- recipe: shared by both legs, verbatim from the c384 point ----------------------------
# DP2 x TP1 per leg: attention data-parallel, the MoE tensor-parallel across the DP ranks (no EP).
# fp8_e4m3 = per-tensor fp8 KV rows read by the AITER sparse MLA kernel (vllm#66036) instead of the
# block-scaled fp8_ds_mla record; it is ALSO the KV transfer format, so P and D must agree.
# Engram tables live in host memory, as at the c384 point; no --monokernel (the DP2 points were
# tuned without it). Block size 128 is what the indexer and SparseMLA prefer.
if [ "$SPEC_MODE" = "golden" ]; then
  SPEC="{\"method\":\"dspark\",\"num_speculative_tokens\":$SPEC_K,\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":$GOLDEN_AL,\"enable_adaptive_verification\":false}"
else
  SPEC='{"method":"dspark","num_speculative_tokens":'"$SPEC_K"',"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false}'
fi
ARGS=(--model "$MODEL" --served-model-name "$SERVED" --language-model-only
      --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice
      --reasoning-parser deepseek_v41 --moe-backend aiter
      --gpu-memory-utilization "$GMU"
      --attention-config '{"indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}'
      --block-size 128 --speculative-config "$SPEC" --max-model-len 1048576
      --disable-uvicorn-access-log
      --tensor-parallel-size 1 --data-parallel-size "$DP" --data-parallel-rpc-port $((29610 + 2 * LEG + ${PORT_SHIFT:-0}))
      --engram-config '{"cpu_offload":true}'
      --max-cudagraph-capture-size 1024 --max-num-batched-tokens 16384
      --kv-cache-dtype fp8_e4m3)

# ---- KV transfer ---------------------------------------------------------------------------
# GEM mode: the KV cache is allocated from amdgpu GEM BOs (charged once by KFD) and registered by
# dma-buf; peer memory must never touch those BOs. peermem mode: bare ibv_reg_mr through the
# peer-memory module, dma-buf off. See cluster/README.md for which one your nodes need.
MC_ENV=(MC_GID_INDEX="$MC_GID_INDEX" MC_DISABLE_HIP=1 MC_MAX_MR_SIZE=1073741824 MC_RDMA_NOTIFY_ENABLED=0
        VLLM_MOONCAKE_BOOTSTRAP_PORT=$((28390 + LEG + ${PORT_SHIFT:-0})) VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800)
# MC_ENV_EXTRA: site Mooncake settings the recipe does not model (space-separated K=V), e.g. MC_IB_TIMEOUT=18.
# shellcheck disable=SC2206
[ -n "${MC_ENV_EXTRA:-}" ] && MC_ENV+=($MC_ENV_EXTRA)
case "$MR_MODE" in
  gem)
    GEM_SO=/usr/local/lib/libhip_gem_alloc.so
    MC_ENV+=(INFERA_AMD_GEM_ALLOCATOR="$GEM_SO" LD_PRELOAD="$GEM_SO" MOONCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0) ;;
  peermem) MC_ENV+=(MOONCAKE_DISABLE_HIP_DMABUF=1) ;;
  # Ordinary KFD memory registered by dma-buf. For a leg whose KV cache another process must map:
  # UMBP's standalone server opens it with hipIpcOpenMemHandle, which GEM/VMM-imported memory
  # refuses. On amdgpu 6.16+ KFD charges this pool twice, so the leg's GMU must leave room for it.
  dmabuf) MC_ENV+=(MOONCAKE_DISABLE_HIP_DMABUF=0) ;;
  *) die "MR_MODE must be gem, peermem or dmabuf, got '$MR_MODE'" ;;
esac
# One NIC per GPU (its PCIe neighbour) when the site names them. Left unset, infera pins every GPU
# to ONE NIC whenever the NICs span several subnets, and all KV then crosses that single NIC.
if [ -n "${RDMA_GPU_NICS:-}" ]; then
  topo="$LOG_DIR/mc-topo-$ROLE.json"; kit_file "$topo"
  python3 - "$GPUS" "$RDMA_GPU_NICS" "$topo" <<'PY' || die "no Mooncake NIC map for GPUs $GPUS from RDMA_GPU_NICS=$RDMA_GPU_NICS"
import json, sys
gpus = [int(g) for g in sys.argv[1].split(",")]
nics = sys.argv[2].split(",")
if max(gpus) >= len(nics):
    sys.exit(f"RDMA_GPU_NICS lists {len(nics)} NICs (position k = GPU k); GPU {max(gpus)} has none")
half = len(nics) // 2
t = {f"cuda:{i}": [[nics[g]], []] for i, g in enumerate(gpus)}
t.update({"cpu:0": [list(dict.fromkeys(nics[:half])), []], "cpu:1": [list(dict.fromkeys(nics[half:])), []]})
json.dump(t, open(sys.argv[3], "w"))
PY
  MC_ENV+=(MC_CUSTOM_TOPO_JSON="$topo")
fi
# Infera's MooncakeConnector subclass in both modes. canonical_kv: P and D run one model with one
# KV cache layout, so every block Mooncake moves is a whole block the prefill's own cache writer
# wrote. Declaring that keeps vLLM's ROCm DeepSeek-V4.1 aiter sparse MLA kernel on — the kernel
# --kv-cache-dtype fp8_e4m3 requires; upstream Mooncake does not claim it and the engine refuses
# fp8_e4m3. Only valid while both legs share the model, KV dtype and block size set above.
MOONCAKE="{\"kv_connector\":\"MooncakeConnector\",\"kv_connector_module_path\":\"infera.engine.vllm.gem_mooncake\",\"kv_role\":\"$KV_ROLE\",\"kv_connector_extra_config\":{\"num_workers\":10,\"device_name\":\"$RDMA_IB_DEVICES\",\"canonical_kv\":true}}"

ROLE_ENV=()
INFERA_ARGS=(--discovery-backend etcd --etcd-endpoint "$ETCD_IP:$ETCD_PORT"
             --request-transport http --kv-event-transport zmq --advertise-host "$MY_IP")
if [ "$ROLE" = "prefill" ]; then
  # Prefix caching on (vLLM default) with KV events, so the router steers each session to the
  # rank holding its prefix. No --prefill-schedule-interval: it admits prefills only every N steps,
  # which on a prefill-only engine idles N-1 of every N steps.
  if [ "${UMBP:-1}" = "1" ]; then
    # standalone: one server process owns one DRAM pool that both DP ranks share (the c384 point);
    # it maps the KV cache over HIP IPC, so it cannot use GEM memory. embedded: each DP rank keeps
    # its own pool in-process (UMBP_GB split across ranks) and takes any KV allocation. The split
    # across the DP ranks happens here: vLLM's UMBP connector divides total_capacity_bytes only
    # among the model-parallel ranks of one engine, and every DP rank is an engine of its own.
    if [ "${UMBP_MODE:-standalone}" = "embedded" ]; then
      UMBPC="{\"kv_connector\":\"UMBPStoreConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"mode\":\"embedded\",\"total_capacity_bytes\":$(( ${UMBP_GB:-449} * 1000000000 / DP )),\"dram_use_hugepages\":false}}"
    else
      umbp_json="$UMBP_EXTRA_JSON"; [ "$RECIPE" = agentx ] && umbp_json="\"lookup_prefetch_limit\":8${umbp_json:+,$umbp_json}"
      UMBPC="{\"kv_connector\":\"UMBPStoreConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"mode\":\"standalone\",\"endpoint\":\"$UMBP_SOCK\"${umbp_json:+,$umbp_json}}}"
      ROLE_ENV+=(UMBP_STANDALONE_ADDRESS="$UMBP_SOCK")
    fi
    KVT="{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_producer\",\"kv_load_failure_policy\":\"recompute\",\"kv_connector_extra_config\":{\"connectors\":[$MOONCAKE,$UMBPC]}}"
  else
    KVT="$MOONCAKE"
  fi
  ARGS+=(--kv-transfer-config "$KVT")
else
  # No prefix cache on decode (every turn's KV arrives from prefill), so no KV events. The router
  # picks the decode DP rank (one target per rank) by in-flight input tokens plus DECODE_REQUEST_WEIGHT
  # per held request (start_router). The prefill cadence of the c384 point is kept: on decode it
  # times the admission of requests whose KV has landed.
  ARGS+=(--kv-transfer-config "$MOONCAKE" --no-enable-prefix-caching
         --prefill-schedule-interval "$D_PSI")
  INFERA_ARGS+=(--no-enable-kv-events --kv-events off)
fi
# ---- AgentX recipe (RECIPE=agentx) on top of the c384 point -----------------------------------
# Every vLLM change it switches on is an upstream PR in the image (vllm-prs.txt); the flags below are
# their opt-ins. Both legs: a4w4 experts (target model only, #72389) with the MoE dispatch as an MXFP4
# all-gather (#72388) and the combine as an FP8 exchange from 1024 gathered tokens (#72385); Engram
# tables and UVA buffers in HIP VMM host memory (#72384), so no host buffer of the engine is KFD
# userptr; shared experts on the aux stream up to 64k tokens.
# Prefill: eager (no graphs) with a 32k batch and long prompts chunked at 8k; the MoE all-gather ->
#   experts -> reduce-scatter split into 3 overlapped slices from 4096 tokens, the shared experts in
#   the windows (#72394); shortest-prefill-first admission (#72396) that asks UMBP for prefix hits of
#   the next 8 waiting requests ahead of admission (#72397).
# Decode: FULL_DECODE_ONLY graphs up to 2304 tokens, 512 sequences, 4k batch, a prefill cadence of 2;
#   the FP8 combine overlapped with GEMM2 in 2 column blocks (#74895); aiter's fused-MoE table with
#   the routed a4w4 buckets 4096 / 512 on the rows of 2048 / 256 (DMOE_MAP; DMOE_MAP= keeps aiter's rows).
# Both: none of the model's a4w4 rows on aiter 0.1.32's `_unsorted` kernels, which fault (engine/dmoe_table.py).
# Both: 4 GiB as the floor of the memory kept free for amd-kernels' serving transients, not the 20 GiB the model
#   declares (vllm#71249). vLLM keeps the profiled peak when that is higher (1.3 GiB on decode, 10.6 on prefill);
#   the rest is KV cache.
RECIPE_ARGS=() RECIPE_ENV=()
if [ "$RECIPE" = agentx ]; then
  RECIPE_ENV=(VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1
              VLLM_MOE_AG_RS_FP8_COMBINE=1 VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS=1024
              VLLM_ROCM_ENGRAM_HIP_VMM=1 VLLM_ROCM_UVA_HIP_VMM=1 VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536)
  KERNEL_CFG='{"amd_kernels":{"serving_transient_gib":4}}'
  if [ "$ROLE" = prefill ]; then
    RECIPE_ARGS=(--kernel-config "$KERNEL_CFG" --compilation-config '{"cudagraph_mode":"NONE"}' --max-num-batched-tokens 32768
                 --long-prefill-token-threshold 8192 --scheduling-policy shortest_prefill_first)
    RECIPE_ENV+=(VLLM_ROCM_MOE_SPLIT_AG_RS=1 VLLM_ROCM_MOE_SPLIT_AG_RS_CHUNKS=3
                 VLLM_ROCM_MOE_SPLIT_AG_RS_MIN_TOKENS=4096 VLLM_ROCM_MOE_SPLIT_AG_RS_SHARED_EXPERTS=1)
  else
    RECIPE_ARGS=(--kernel-config "$KERNEL_CFG" --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' --max-num-batched-tokens 4096
                 --max-cudagraph-capture-size 2304 --max-num-seqs 512)
    RECIPE_ENV+=(VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS=2)
  fi
  # aiter's fused-MoE table without the _unsorted rows, on decode also with DMOE_MAP's buckets.
  fmoe_map=""; [ "$ROLE" = decode ] && fmoe_map="${DMOE_MAP-4096=2048,512=256}"
  kit_file "$LOG_DIR/fmoe-$ROLE.log"
  docker exec -e HIP_VISIBLE_DEVICES="$GPUS" "$CTR" python3 "$DIR/dmoe_table.py" --map "$fmoe_map" \
      --out "$LOG_DIR/fmoe-$ROLE.csv" > "$LOG_DIR/fmoe-$ROLE.log" 2>&1 \
    || { tail -5 "$LOG_DIR/fmoe-$ROLE.log"; die "dmoe_table.py failed (map '$fmoe_map')"; }
  RECIPE_ENV+=(AITER_CONFIG_FMOE="$LOG_DIR/fmoe-$ROLE.csv")
fi
ARGS+=("${RECIPE_ARGS[@]}"); ROLE_ENV+=("${RECIPE_ENV[@]}")
# EXTRA_ENGINE_ARGS: the wrapper's escape hatch for vLLM flags this script does not model.
# Unquoted on purpose so several flags in one string word-split.
# shellcheck disable=SC2206
[ -n "${EXTRA_ENGINE_ARGS:-}" ] && ARGS+=($EXTRA_ENGINE_ARGS)
if [ "$ROLE" = "prefill" ]; then ARGS+=("${P_ARGS_X[@]}"); ROLE_ENV+=("${P_ENV_X[@]}")
else ARGS+=("${D_ARGS_X[@]}"); ROLE_ENV+=("${D_ENV_X[@]}"); fi

# ---- env -----------------------------------------------------------------------------------
# AITER and graph settings are the c384 point's. The last block is stability, not performance:
# uvicorn's 5 s keep-alive races the Rust router's idle pool (502 on a reused connection); long
# agentic prompts overrun the 30 s chat-template render timeout; VLLM_SERVER_DEV_MODE exposes the
# reset_prefix_cache endpoint the router's kv-aware policy calls at start.
ENGINE_ENV=(HIP_VISIBLE_DEVICES="$GPUS" CUDA_VISIBLE_DEVICES="$GPUS"
            VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE
            AITER_TRITON_LOG_LEVEL=ERROR VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True
            VLLM_USE_BREAKABLE_CUDAGRAPH=1 OMP_NUM_THREADS=1 VLLM_USE_RUST_FRONTEND=1 PYTHONUNBUFFERED=1
            VLLM_HOST_IP="$MY_IP" VLLM_PORT=$((40000 + 2000 * LEG + ${PORT_SHIFT:-0})) VLLM_DP_MASTER_PORT=$((29511 + 2 * LEG + ${PORT_SHIFT:-0}))
            VLLM_ENGINE_READY_TIMEOUT_S="${READY_TIMEOUT:-3600}" INFERA_ENGINE_READY_TIMEOUT="${READY_TIMEOUT:-3600}"
            PYTHONHASHSEED=0
            VLLM_HTTP_TIMEOUT_KEEP_ALIVE=120 VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT=600 PYTHONFAULTHANDLER=1
            VLLM_SERVER_DEV_MODE=1
            # rocprofiler-sdk's queue interception (ROCPROFILER_QUEUE_INTERPOSITION=0 in the vLLM ROCm image) reuses
            # signals under the segmented HIP-graph executor (decode DP2 deadlocks) and drops stream priorities and
            # CU masks; nothing here profiles through it. Cost: torch profiler traces lose their GPU kernels.
            ROCPROFILER_REGISTER_ENABLED=0
            # No transparent huge pages for the engine processes: THP faults drive direct compaction, which
            # migrates pinned host pages and makes KFD evict the GPU queues (multi-second stalls on shared hosts).
            INFERA_VLLM_THP_DISABLE="${THP_DISABLE:-1}")

cmd=$(printf '%q ' env "${ENGINE_ENV[@]}" "${MC_ENV[@]}" "${ROLE_ENV[@]}" python3 -m infera.engine.vllm \
  "${INFERA_ARGS[@]}" --host 0.0.0.0 --port "$PORT" "${ARGS[@]}")
# $ROLE.cmd only records the launch: what runs is $cmd, never the file read back.
kit_file "$LOG_DIR/$ROLE.cmd"
{ echo "# $(date -u +%FT%TZ) $ROLE leg: GPUs $GPUS (DP$DP) port $PORT spec=$SPEC_MODE umbp=${UMBP:-1} mr=$MR_MODE"
  echo "$cmd"; } > "$LOG_DIR/$ROLE.cmd" || warn "could not record the launch command in $LOG_DIR/$ROLE.cmd"
log "$ROLE on $MY_IP:$PORT — GPUs $GPUS (DP$DP) spec=$SPEC_MODE umbp=${UMBP:-1} mr=$MR_MODE -> $LOG"
docker exec -d "$CTR" bash -c "$cmd > $(printf %q "$LOG") 2>&1"
