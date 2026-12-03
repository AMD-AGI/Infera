#!/usr/bin/env bash
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Start one engine container on THIS node: a TP1 x PP4 prefill with a
# host-memory HiCache tier, or the TP + DP-attention decode (4 or 8 GPUs); both
# legs carry EAGLE MTP.
# This file carries the tuned AgentX recipe (README "Recipe"), including the
# source patches, KF kernels and tuned GEMM rows mounted over the image; site
# values come from env.sh. Normally called by up.sh (the decode over ssh).
#
# Usage: bash engine/worker.sh prefill 0|1
#        bash engine/worker.sh decode [0|1]
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=common.sh
source "$KIT/engine/common.sh"

role="${1:-}" idx="${2:-0}"
case "$role" in
prefill)
    [[ "$idx" == 0 || "$idx" == 1 ]] || die "usage: worker.sh prefill 0|1"
    gpus_var="PREFILL${idx}_GPUS"
    gpus="${!gpus_var}" node_ip="$PREFILL_NODE_IP" name="$CTR-prefill$idx"
    port=$((PREFILL_PORT + 256 * idx))
    ;;
decode)
    [[ "$idx" == 0 || "$idx" == 1 ]] || die "usage: worker.sh decode [0|1]"
    gpus="$DECODE_GPUS" name="$DECODE_CONTAINER"
    [[ "$idx" == 0 ]] || gpus="$DECODE1_GPUS" name="$CTR-decode1"
    node_ip="$DECODE_NODE_IP" port=$((DECODE_PORT + 256 * idx))
    ;;
*) die "usage: worker.sh prefill 0|1 | decode [0|1]" ;;
esac
n_gpus=$(($(tr -cd , <<<"$gpus" | wc -c) + 1))
[[ "$role" != prefill || "$n_gpus" == 4 ]] || die "a prefill is TP1 x PP4: $gpus_var needs 4 GPUs"

# NCCL / gloo / SGLang bind to the interface that carries this node's IP.
nic="$(ip -o -4 addr show | awk -v ip="$node_ip" '$4 ~ ("^" ip "/") {print $2; exit}')"
[[ -n "$nic" ]] || die "no local interface has $node_ip; run worker.sh $role on its own node"

env=(
    "HIP_VISIBLE_DEVICES=$gpus"
    "SGLANG_HOST_IP=$node_ip" "HOST_IP=$node_ip"
    "SGLANG_LOCAL_IP_NIC=$nic" "GLOO_SOCKET_IFNAME=$nic" "NCCL_SOCKET_IFNAME=$nic"
    NCCL_IB_DISABLE=1 NCCL_IGNORE_CPU_AFFINITY=1 HSA_NO_SCRATCH_RECLAIM=1 HIP_FORCE_DEV_KERNARG=1
    AITER_USE_FLYDSL_MOE_SORTING=1 PYTHONHASHSEED=0 SAFETENSORS_FAST_GPU=1
    SGLANG_DP_USE_GATHERV=1 SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=0
    # Mooncake: every rank sees all rails; each destination GPU is pinned to
    # one HCA on both hosts, and the RC ACK timeout outlasts NIC stalls.
    # MC_DISABLE_HIP: a decode on the prefill node would otherwise get its KV
    # through Mooncake's HIP transport (XGMI peer copies, ~1 GB/s per transfer
    # under load), not RDMA loopback on the destination's rail (README note 12).
    "MC_TE_FILTERS=$RDMA_DEVICES" "MC_GID_INDEX=$MC_GID_INDEX"
    "MOONCAKE_DISABLE_HIP_DMABUF=$MOONCAKE_DISABLE_HIP_DMABUF"
    MC_DISABLE_HIP=1 MC_ENABLE_DEST_DEVICE_AFFINITY=1 MC_ENABLE_DEST_LOCAL_RAIL=1
    MC_IB_TIMEOUT=18 RDMAV_FORK_SAFE=1
    # KV buffers are registered in chunks of at most this size: ionic refuses
    # a 2 GiB chunk of an allocation that starts 1 GiB-aligned (README note 8).
    MC_MAX_MR_SIZE=1073741824
    # The legs load in parallel, and under load a request can wait minutes for
    # its KV; the 300 s defaults give up first.
    SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1800 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1800
    # AgentX keeps connections idle between the turns of a session.
    SGLANG_TIMEOUT_KEEP_ALIVE=900
    INFERA_ENGINE_READY_TIMEOUT=3600
)
args=(
    --model-path "$MODEL" --served-model-name "$SERVED_MODEL" --trust-remote-code
    --host "$node_ip" --port "$port" --advertise-host "$node_ip"
    --discovery-backend etcd --etcd-endpoint "$PREFILL_NODE_IP:$ETCD_PORT"
    --request-transport http --kv-event-transport zmq
    --disaggregation-mode "$role" --disaggregation-transfer-backend mooncake
    --disaggregation-ib-device "$RDMA_DEVICES"
    --ep-size 1
    --kv-cache-dtype fp8_e4m3 --dsa-prefill-backend triton --dsa-decode-backend triton
    --max-running-requests 256
    --enable-fused-qk-norm-rope --enable-aiter-allreduce-fusion
    --reasoning-parser glm45 --tool-call-parser glm47
    --enable-metrics --enable-cache-report --watchdog-timeout 3600
    # The prefill needs the decode's EAGLE flags too: without its NextN layer
    # the transfer carries no draft KV, and the decode's draft layer reads
    # uninitialised KV for every prompt token (README note 10). MTP_STEPS
    # draft steps (env.sh): which one pays depends on the decode load (README
    # "Recipe").
    --speculative-algorithm EAGLE --speculative-num-steps "$MTP_STEPS" --speculative-eagle-topk 1
    --speculative-num-draft-tokens $((MTP_STEPS + 1))
)
# index_share_for_mtp_iteration is the checkpoint's own value (true); the published recipe passed it explicitly because
# SGLang v0.5.22 defaulted it off. RECIPE=main keeps the checkpoint's value.
[[ "$RECIPE" == main ]] || args+=(--json-model-override-args '{"index_share_for_mtp_iteration":true}')
# Whole-file copies from patches/ (README "Source patches"), as src:dst pairs. RECIPE=main mounts none.
patch_files=()
add_patch() { local group="$1" f; shift; [[ "$RECIPE" != main ]] || return 0; for f in "$@"; do patch_files+=("$KIT/patches/$group/$f:$SRT/$f"); done; }
if [[ "$role" == prefill ]]; then
    # Per-call hipHostRegister limit: keeps each 250 GB host pool in one
    # registration (the 256 GB default would split it).
    env+=(SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512)
    # GLM-5.2 has 78 layers; the last stage also holds the LM head and the
    # NextN draft layer, so it takes two fewer.
    env+=(SGLANG_PP_LAYER_PARTITION=20,20,20,18)
    # Stage-to-stage sends overlap the next micro-batch's compute; an eviction
    # frees at least 512K tokens, since each write_back eviction waits for the
    # running forward (patches/evict-headroom); the device-to-host backup copy
    # runs 16 workgroups instead of 2 (patches/hicache-backup-quota).
    env+=(SGLANG_OPT_USE_TOPK_V2=true SGLANG_PP_COMM_OVERLAP=1)
    # main: no evict-headroom patch (#48047, made moot by #50469); the backup quota is the default since #48042.
    [[ "$RECIPE" == main ]] || env+=(SGLANG_EVICT_HEADROOM_TOKENS=524288 SGLANG_HICACHE_BACKUP_BLOCK_QUOTA=16)
    add_patch pp-chunk-wait disaggregation/prefill.py
    add_patch evict-headroom mem_cache/unified_radix_cache.py
    add_patch hicache-backup-quota mem_cache/pool_host/mla.py mem_cache/pool_host/dsa.py
    args+=(
        # Pipeline parallelism needs the overlap scheduler off. 8k chunks keep
        # a stage short, so a small prefill does not wait behind a long one
        # through all four stages (README note 11); one micro-batch in flight
        # per stage beyond the running one.
        --tp-size 1 --pp-size 4 --disable-overlap-schedule --pp-async-batch-depth 1
        --disable-custom-all-reduce
        --chunked-prefill-size 8192 --max-prefill-tokens 8192
        --mem-fraction-static 0.88 --schedule-policy shortest-prefill-first
        --disaggregation-bootstrap-port $((BOOTSTRAP_PORT + idx))
        --enable-kv-events --kv-events on
        --kv-events-bind "tcp://0.0.0.0:$((KV_EVENTS_PORT + 8 * idx))"
        --kv-snapshot-port $((KV_SNAPSHOT_PORT + idx))
    )
    [[ "$PREFILL_HICACHE" == 0 ]] || args+=(
        --enable-hierarchical-cache --hicache-size "$HICACHE_SIZE_GB" --hicache-ratio 1.5
        --hicache-write-policy write_back --hicache-io-backend kernel --hicache-mem-layout page_first
    )
    read -ra extra <<<"$PREFILL_EXTRA_ARGS"
else
    if [[ -n "$SIM_ACCEPT_LEN" ]]; then
        env+=("SGLANG_SIMULATE_ACC_LEN=$SIM_ACCEPT_LEN"
            SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token)
    fi
    # MoE token gather / combine through aiter's collectives inside the decode
    # graphs (needs patches/dsa-graph-variant: every DP rank must replay the
    # same graph variant); the max_new_tokens estimate of a running request is
    # clipped to 8 steps, so the scheduler admits by what decode can use soon.
    # main: MAX_LEN gather + aiter reduce-scatter is the default under speculative decoding, and the KF top-k that
    # TOPK_V2=false selected is not mounted; custom all-reduce is safe there with #36088's copy-in.
    if [[ "$RECIPE" == main ]]; then
        env+=(SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8)
    else
        env+=(SGLANG_OPT_USE_TOPK_V2=false SGLANG_USE_ROCM700A=0 SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8)
    fi
    add_patch dsa-graph-variant layers/attention/graph_variants.py \
        model_executor/runner/decode_cuda_graph_runner.py model_executor/forward_batch_info.py \
        managers/schedule_batch.py managers/scheduler_components/dp_attn.py batch_overlap/two_batch_overlap.py
    if [[ "$DRAFT_MOE_FP8" == 1 && "$RECIPE" != main ]]; then
        # The NextN draft layer's MoE in FP8 (per-token activations, per-channel
        # weights quantized at load); patches/draft-moe-fp8 backports the Quark
        # exclusion fix it needs (sglang#45800). Not InferenceX-submittable:
        # the draft must run in the precision it ships in (README "InferenceX").
        env+=(SGLANG_GLM_NEXTN_MOE_PTPC=1)
        add_patch draft-moe-fp8 models/glm4_moe.py
    fi
    args+=(
        --tp-size "$n_gpus" $([[ "$RECIPE" == main ]] && echo "--attn-dp-size $n_gpus" || echo "--dp-size $n_gpus --enable-dp-attention") --chunked-prefill-size 32768
        --mem-fraction-static 0.95 --cuda-graph-max-bs-decode 256 --tokenizer-worker-num 4
        --stream-interval 30
        --no-enable-kv-events --kv-events off
    )
    read -ra extra <<<"$DECODE_EXTRA_ARGS"
fi
args+=("${extra[@]}")
role_env_var="${role^^}_ENV_EXTRA"
for kv in $ENGINE_ENV_EXTRA ${!role_env_var}; do env+=("$kv"); done
env_args=()
for kv in "${env[@]}"; do env_args+=(-e "$kv"); done

cmd=(python3 -m infera.engine.sglang "${args[@]}")
# Both prefills run with --ipc host on one node, and RCCL names shared memory
# after process ids, which start low in every container: prefill 1 burns
# 30,000 pids first so its ranks never collide with prefill 0's (README note 4).
# A decode placed on the prefill node (DECODE_NODE_IP == PREFILL_NODE_IP, with
# PREFILL_WORKERS=1), and decode 1 next to decode 0, share a namespace the same
# way and burn them the same way.
if [[ "$role" == prefill && "$idx" == 1 ]] ||
    [[ "$role" == decode && ("$idx" == 1 || "$DECODE_NODE_IP" == "$PREFILL_NODE_IP") ]]; then
    cmd=(bash -c 'i=0; while [ $i -lt 30000 ]; do ( : ); i=$((i + 1)); done; exec "$@"' _ "${cmd[@]}")
fi

# Caches persist per container and image in named volumes: /root/.cache
# (Triton, HF) and AITER's module directory, which a new volume copies from
# the image.
image_id="$(docker image inspect -f '{{.Id}}' "$IMAGE")"
mounts=(-v "$MODEL:$MODEL:ro"
    -v "$name-cache-${image_id:7:12}:/root/.cache"
    -v "$name-aiter-jit-${image_id:7:12}:/sgl-workspace/aiter/aiter/jit")
# Host libionic, so the entrypoint can match the host ionic kernel ABI.
[[ "$KIT_NO_HOST_LIBIONIC" == 1 || ! -e /lib/x86_64-linux-gnu/libionic.so ]] ||
    mounts+=(-v /lib/x86_64-linux-gnu/libionic.so:/host-libionic/libionic.so:ro)
role_mnt_var="${role^^}_MOUNT_EXTRA"
for mx in $ENGINE_MOUNT_EXTRA ${!role_mnt_var}; do mounts+=(-v "$mx"); done
role_cap_var="${role^^}_MEM_CAP"
[[ -z "${!role_cap_var}" ]] || mounts+=(--memory "${!role_cap_var}")
for pf in "${patch_files[@]}"; do mounts+=(-v "$pf:ro"); done
if [[ "$role" == decode ]]; then
    # Decode GEMM rows tuned for these shapes, merged by aiter with its own
    # tables from model_configs/ (README "Tuned GEMM rows").
    for csv in $([[ "$RECIPE" == main ]] || echo "$KIT"/aiter_csv/*.csv); do
        mounts+=(-v "$csv:/sgl-workspace/aiter/aiter/configs/model_configs/$(basename "$csv"):ro")
    done
    if [[ "$KF_KERNELS" == 1 && "$RECIPE" != main ]]; then
        # KernelForge kernels for sparse MLA, the DSA indexer and the MXFP4
        # MoE, installed over SGLang's by kf_overlay/sitecustomize.py in every
        # python process (README "KF kernels").
        mounts+=(-v "$KIT/kf_overlay:/kf_overlay:ro")
        env_args+=(-e PYTHONPATH=/kf_overlay -e YIHOU_KF_SPARSE=1 -e YIHOU_KF_INDEXER=1 -e YIHOU_KF_MOE=1)
    fi
fi

docker run -d --name "$name" --network host --ipc host --shm-size 32g \
    --device /dev/kfd --device /dev/dri --device /dev/infiniband \
    --group-add video --group-add render --cap-add SYS_PTRACE --cap-add IPC_LOCK \
    --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --ulimit nofile=65536:65536 \
    "${mounts[@]}" "${env_args[@]}" "$IMAGE" "${cmd[@]}" >/dev/null
echo "started $name on $(hostname -s) GPUs $gpus, port $port"
