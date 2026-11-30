#!/usr/bin/env bash
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Start one engine container: the TP1 x PP4 prefill on GPUs 0-3 (with a CPU KV
# tier), or the DP4 decode on GPUs 4-7; both carry MTP. KV moves prefill ->
# decode over Mooncake RDMA loopback on the node's NICs.
# This file carries the tuned recipe; site values come from env.sh. Normally
# called by up.sh.
#
# Usage: bash engine/worker.sh prefill|decode
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=common.sh
source "$KIT/engine/common.sh"
load_run

role="${1:-}"
case "$role" in
prefill) gpus=0,1,2,3 port="$PREFILL_PORT" ;;
decode) gpus=4,5,6,7 port="$DECODE_PORT" ;;
*) die "usage: worker.sh prefill|decode" ;;
esac
name="$CTR-$role"

# Mooncake topology: host buffers use the NICs of their socket; GPU buffers
# have no entry, so they may use any NIC, and with
# MC_RDMA_WRITE_PREFER_DEST_NIC=1 (Mooncake#4540) both ends of a write use the
# same-named NIC, which is all these hosts route (ionic_k reaches only ionic_k).
# Pinning each GPU to its own NIC (hip:<i> entries) leaves prefill / decode
# pairs on different NICs that cannot reach each other: at C152 KV transfers
# failed and throughput fell from ~70k to 27.7k tok/s/GPU.
mkdir -p "$RUN_DIR/config"
topo="$RUN_DIR/config/topo-$role.json"
python3 - "$topo" "$RDMA_DEVICES" <<'PY'
import json, sys
out, nics = sys.argv[1], sys.argv[2].split(",")
assert len(nics) == 8, "RDMA_DEVICES must list 8 NICs, GPU order 0..7"
json.dump({"cpu:0": [nics[:4], []], "cpu:1": [nics[4:], []]}, open(out, "w"), indent=1)
PY

env=(
    "HIP_VISIBLE_DEVICES=$gpus" "VLLM_HOST_IP=$NODE_IP"
    PYTHONHASHSEED=0 SAFETENSORS_FAST_GPU=1 HSA_NO_SCRATCH_RECLAIM=1 PYTHONFAULTHANDLER=1
    VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 NCCL_IB_DISABLE=1 RDMAV_FORK_SAFE=1
    # Loading the weights takes ~10 minutes; vLLM's 600 s default gives up first.
    VLLM_ENGINE_READY_TIMEOUT_S=3600 INFERA_ENGINE_READY_TIMEOUT=3600
    # Mooncake: RDMA even between the two engines of this node (never HIP IPC),
    # both ends of a write on the same-named NIC (Mooncake#4540),
    # an RC ACK timeout that outlasts NIC stalls (#4541), and KV buffers
    # registered in chunks of at most 1 GiB.
    "MC_CUSTOM_TOPO_JSON=$topo" "MC_GID_INDEX=$MC_GID_INDEX" MC_DISABLE_HIP=1 MC_RDMA_WRITE_PREFER_DEST_NIC=1
    MC_IB_TIMEOUT=18 MC_MAX_MR_SIZE=1073741824
    # The GEM allocator refuses to start unless Mooncake's KFD pin workaround
    # (a peer-memory registration) is off; harmless without GEM.
    MC_HIP_KFD_PIN_FIX=0
    "MOONCAKE_DISABLE_HIP_DMABUF=$((1 - GEM))"
    "VLLM_MOONCAKE_BOOTSTRAP_PORT=$BOOTSTRAP_PORT" VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800
    # AgentX keeps connections idle between the turns of a session, and renders
    # chat templates of 100K-token conversations.
    VLLM_HTTP_TIMEOUT_KEEP_ALIVE=120 VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT=600
)
module=""
if [[ "$GEM" == 1 ]]; then
    gem=/opt/infera-gem/libhip_gem_alloc.so
    env+=("INFERA_AMD_GEM_ALLOCATOR=$gem" "LD_PRELOAD=$gem")
    module=',"kv_connector_module_path":"infera.engine.vllm.gem_mooncake"'
fi
nics="$(tr ',' '\n' <<<"$RDMA_DEVICES" | sort -u | paste -sd, -)"
mooncake="{\"kv_connector\":\"MooncakeConnector\"$module,\"kv_role\":\"kv_ROLE\",\"kv_connector_extra_config\":{\"num_workers\":10,\"device_name\":\"$nics\"}}"

# MTP on both engines: the prefill computes the draft layer's KV so the
# transfer carries it. The decode verifies with real acceptance, or with
# InferenceX's synthetic acceptance (AgentX scoring) when SIM_ACCEPT_LEN is set.
spec="{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_N}"
args=(
    --discovery-backend etcd --etcd-endpoint "$NODE_IP:$ETCD_PORT" --request-transport http
    --kv-event-transport zmq --advertise-host "$NODE_IP"
    --model "$MODEL" --served-model-name "$SERVED_MODEL" --trust-remote-code --host 0.0.0.0 --port "$port"
    --kv-cache-dtype fp8_e4m3 --block-size 64 --enable-prefix-caching
    --reasoning-parser glm45 --tool-call-parser glm47 --enable-auto-tool-choice
    --renderer-num-workers 4 --api-server-count 1 --max-num-seqs 64
    # Numerics (InferenceX allows them when the evals pass): MXFP4 indexer K
    # cache and online FP8 per-channel on the dense projections of target layers
    # 0-77; the MTP draft layer 78 keeps its shipped precision.
    --attention-config '{"indexer_kv_dtype":"mxfp4"}'
    --quantization-config "$(python3 -c 'import json, sys; print(json.dumps(json.load(open(sys.argv[1])), separators=(",", ":")))' "$KIT/engine/dense_fp8_qcfg.json")"
)
if [[ "$role" == prefill ]]; then
    # GLM-5.2 has 78 layers; the last stage also holds the LM head and the
    # NextN draft layer, so it takes two fewer.
    env+=(VLLM_PP_LAYER_PARTITION=20,20,20,18 VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS=512)
    cpu_tier="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":$CPU_KV_BYTES,\"eviction_policy\":\"lru\"}}"
    kv="{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_producer\",\"kv_connector_extra_config\":{\"connectors\":[${mooncake/kv_ROLE/kv_producer},$cpu_tier]}}"
    args+=(
        --tensor-parallel-size 1 --pipeline-parallel-size 4 --gpu-memory-utilization 0.88
        # 4k chunks keep a stage short; a long prompt's chunks yield to short ones.
        --max-num-batched-tokens 4096 --long-prefill-token-threshold 2048
        --cache-aware-admission-window 128 --cache-aware-admission-threshold 0.0
        --speculative-config "$spec" --kv-transfer-config "$kv"
    )
    read -ra extra <<<"$PREFILL_EXTRA_ARGS"
else
    # The decode's MoE dispatch quantizes to MXFP4 before its one all-gather per
    # layer (vLLM fork PRs #15, #16), and the DSA indexer decode top-k is the
    # exact Triton kernel (#17); all three are off by default in the patches.
    env+=(VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1 VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH_PACK=1
        VLLM_ROCM_USE_TRITON_INDEXER_DECODE_TOPK=1)
    [[ -z "$SIM_ACCEPT_LEN" ]] ||
        spec="{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_N,\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":$SIM_ACCEPT_LEN}"
    # One router target per DP rank: the router picks the rank (X-Data-Parallel-Rank).
    args+=(
        --data-parallel-size 4 --tensor-parallel-size 1 --data-parallel-rpc-port "$DP_RPC_PORT"
        --gpu-memory-utilization 0.95 --max-num-batched-tokens 2048 --stream-interval 30
        --no-enable-kv-events --kv-events off
        --speculative-config "$spec" --kv-transfer-config "${mooncake/kv_ROLE/kv_consumer}"
    )
    read -ra extra <<<"$DECODE_EXTRA_ARGS"
fi
args+=("${extra[@]}")
env_args=()
for kv in "${env[@]}"; do env_args+=(-e "$kv"); done

# Caches persist per image in a named volume (Triton, AITER JIT, HF).
image_id="$(docker image inspect -f '{{.Id}}' "$IMAGE")"
mounts=(-v "$MODEL:$MODEL:ro" -v "$RUN_DIR/config:$RUN_DIR/config:ro" -v "$CTR-cache-${image_id:7:12}:/root/.cache")
# Host libionic, so the entrypoint can match the host ionic kernel ABI.
[[ ! -e /lib/x86_64-linux-gnu/libionic.so ]] ||
    mounts+=(-v "$(readlink -f /lib/x86_64-linux-gnu/libionic.so):/host-libionic/libionic.so:ro")
# The image has no render group: add the host's group ids.
groups=()
for g in video render; do
    gid="$(getent group "$g" | cut -d: -f3 || true)"
    [[ -z "$gid" ]] || groups+=(--group-add "$gid")
done

docker run -d --name "$name" --network host --ipc host --shm-size 32g \
    --device /dev/kfd --device /dev/dri --device /dev/infiniband "${groups[@]}" \
    --cap-add SYS_PTRACE --cap-add IPC_LOCK --security-opt seccomp=unconfined \
    --ulimit memlock=-1:-1 --ulimit nofile=65536:65536 \
    "${mounts[@]}" "${env_args[@]}" "$IMAGE" python3 -m infera.engine.vllm "${args[@]}" >/dev/null
echo "started $name GPUs $gpus, port $port"
