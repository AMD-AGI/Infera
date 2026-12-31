#!/bin/bash
# DeepSeek-V4.1 Flash, SGLang 2P1D with the Infera 0.3.4 router, arm inf1b (2026-12-10) on one MI355X node: P0 on
# GPUs 0,1 and P1 on 2,3 (TP2 DP2 EP2), D0 on 4-7 (TP4 DP4 EP4). Derived from Infera 0d6a85acf (see SOURCE.json): the
# engine and router commands are the recorded lines; env and docker flags are the bring-up's launcher resolved for inf1b.
# Set NODE_IP (routable address the engines advertise), MODEL_DIR, LOCAL_DIR and TRITON_CACHE (node-local), RUN_DIR,
# GEM_DIR (libhip_gem_alloc.so, SGLang Mooncake overlay utils.py and conn.py) and ENGRAM_OVERLAY (engram.py), both not
# in the Wiki, and IMAGE: lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111 plus pip install --no-deps --no-cache-dir of
# two PyPI wheels. Digests as recorded (the base digest on 2026-12-01, not re-read on the run node):
#   base sha256:190c60d49255f084121606f63728265c27dfd98acbfa3eb4996928c128b57a1c
#   amd_infera-0.3.4-py3-none-manylinux_2_28_x86_64.whl b06eb07e3590f29bde0dc17ebdd97e809bf8457cbfc103428ae5c5434e5eda7d
#   nats_py-2.16.0-py3-none-any.whl aeb1ff123966c05833d26c7df7e1d54c1c6d32b612428b21677a2e921f1fecae
set -euo pipefail
: "${NODE_IP:?}" "${MODEL_DIR:?}" "${LOCAL_DIR:?}" "${TRITON_CACHE:?}" "${RUN_DIR:?}" "${GEM_DIR:?}" "${ENGRAM_OVERLAY:?}" "${IMAGE:?}"
SGL=/sgl-workspace/sglang/python/sglang/srt
# Engine env, passed as docker -e in this order: ENV, ROCR_VISIBLE_DEVICES, XFER, then the role's list. A later value
# of a repeated name replaces the earlier one.
ENV=(PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 SGLANG_TIMEOUT_KEEP_ALIVE=900 SGLANG_DEFAULT_THINKING=1 SGLANG_DSV41_REASONING_EFFORT=high
  SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1 SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=shared SGLANG_USE_AITER=1 SGLANG_USE_ROCM700A=0
  TRITON_HIP_USE_ASYNC_COPY=0 ROCM_QUICK_REDUCE_QUANTIZATION=INT8 SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=true SGLANG_OPT_HIP_FLYDSL_MXFP8=1
  SGLANG_HIP_FP4_INDEXER_ROWGROUP=1 TORCH_BLAS_PREFER_HIPBLASLT=1 HSA_NO_SCRATCH_RECLAIM=0 GPU_MAX_HW_QUEUES=5 SGLANG_SHARED_EXPERT_TP1=1
  SGLANG_DP_SHARED_EXPERT_LOCAL=1 SGLANG_DP_USE_GATHERV=1 SGLANG_DP_USE_REDUCE_SCATTER=1 SGLANG_AITER_CAPTURE_COPY_IN=1
  SGLANG_HIP_DSV41_INDEX_K_PAGE8=1 SGLANG_SIMULATE_ACC_LEN=3.51 SGLANG_SIMULATE_ACC_METHOD=match-expected
  SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token SGLANG_CUDA_COREDUMP_BEFORE_CRASH=0 SGLANG_PYSPY_DUMP_BEFORE_CRASH=0
  SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=3600 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=3600
  SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK=1 HF_HOME=/cache/hf XDG_CACHE_HOME=/cache/xdg TRITON_CACHE_DIR=/cache/triton)
XFER=(TRITON_CACHE_DIR=/tcache MC_GID_INDEX=1 MC_MAX_MR_SIZE=1073741824 MC_IB_TIMEOUT=18 MC_RDMA_NOTIFY_ENABLED=0 MC_HIP_KFD_PIN_FIX=0
  MC_DISABLE_HIP=1 LD_PRELOAD=/usr/local/lib/libhip_gem_alloc.so INFERA_AMD_GEM_ALLOCATOR=/usr/local/lib/libhip_gem_alloc.so
  SGLANG_MOONCAKE_CUSTOM_MEM_POOL=AMD_GEM MOONCAKE_DISABLE_HIP_DMABUF=0 HIP_GEM_PIN_NIC=ionic_2
  INFERA_ENGINE_READY_TIMEOUT=3600 INFERA_DEFAULT_KV_FP8=0)
P_ENV=(HSA_NO_SCRATCH_RECLAIM=1 HSA_ENABLE_QUEUE_FAULT_MESSAGE=1 SGLANG_ENGRAM_HOST_GTT=1 HSA_USERPTR_FOR_PAGED_MEM=0
  SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank)
D_ENV=(SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000 "${P_ENV[@]}")
engine() {  # engine <name> <gpus> <role env array> <recorded command>
  local name=$1 gpus=$2 e env=()
  local -n role=$3
  mkdir -p "$LOCAL_DIR/$name/root" "$LOCAL_DIR/$name/tmp" "$LOCAL_DIR/$name/cache" "$RUN_DIR/$name" "$TRITON_CACHE"
  for e in "${ENV[@]}" "ROCR_VISIBLE_DEVICES=$gpus" "${XFER[@]}" "${role[@]}"; do env+=(-e "$e"); done
  docker run -d --rm --name "dsv41rt-$name" --network host --ipc host --pid host --device /dev/kfd --device /dev/dri \
    --device /dev/infiniband --group-add video --cap-add SYS_PTRACE --cap-add IPC_LOCK --security-opt seccomp=unconfined \
    --shm-size 64g --ulimit nofile=1048576:1048576 --ulimit memlock=-1 -v "$MODEL_DIR:/models/DeepSeek-V4.1-Flash:ro" \
    -v "$LOCAL_DIR/$name/root:/root" -v "$LOCAL_DIR/$name/tmp:/tmp" -v "$LOCAL_DIR/$name/cache:/cache" \
    -v "$RUN_DIR/$name:/maintainer/run" -v "$TRITON_CACHE:/tcache" \
    -v /usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
    -v /etc/libibverbs.d/ionic.driver:/etc/libibverbs.d/ionic.driver:ro \
    -v "$GEM_DIR/libhip_gem_alloc.so:/usr/local/lib/libhip_gem_alloc.so:ro" \
    -v "$GEM_DIR/utils.py:$SGL/disaggregation/mooncake/utils.py:ro" -v "$GEM_DIR/conn.py:$SGL/disaggregation/mooncake/conn.py:ro" \
    -v "$ENGRAM_OVERLAY:$SGL/layers/engram.py:ro" "${env[@]}" --entrypoint bash "$IMAGE" -c "$4"
}
docker run -d --rm --name dsv41rt-etcd --network host --entrypoint /usr/local/bin/etcd quay.io/coreos/etcd:v3.5.14 \
  --data-dir /tmp/etcd --advertise-client-urls http://127.0.0.1:23790 --listen-client-urls http://127.0.0.1:23790 \
  --listen-peer-urls http://127.0.0.1:23800 --initial-advertise-peer-urls http://127.0.0.1:23800 \
  --initial-cluster default=http://127.0.0.1:23800
engine p0 0,1 P_ENV "ibv_devices > /maintainer/run/ibv_devices.txt 2>&1; python3 -m infera.engine.sglang --model-path /models/DeepSeek-V4.1-Flash --served-model-name deepseek-ai/DeepSeek-V4.1-Flash --host 0.0.0.0  --trust-remote-code --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --enforce-shared-experts-fusion  --fp8-gemm-backend aiter --cuda-graph-backend-prefill disabled --reasoning-parser auto --tool-call-parser auto  --tokenizer-backend fastokens --tokenizer-worker-num 2 --image-processor-backend pil --watchdog-timeout 3600 --enable-metrics --port 6100 --nccl-port 17500  --engine-info-bootstrap-port 26789 --disaggregation-mode prefill --disaggregation-transfer-backend mooncake --disaggregation-ib-device ionic_2  --disaggregation-bootstrap-port 28998 --enable-decoder-swa-bounded-replay --tensor-parallel-size 2 --data-parallel-size 2 --expert-parallel-size 2 --enable-dp-attention --enable-dp-lm-head --enable-dp-attention-local-control-broadcast --load-balance-method follow_bootstrap_room --mem-fraction-static 0.85 --chunked-prefill-size 65536 --swa-prefix-tails 12288 --schedule-policy shortest-prefill-first --max-running-requests 512 --cuda-graph-max-bs-decode 128 --mem-fraction-static 0.85 --swa-prefix-tails 2048 --chunked-prefill-size 32768 --enable-hierarchical-cache --hicache-ratio 1.5 --discovery-backend etcd --etcd-endpoint 127.0.0.1:23790 --request-transport http --kv-event-transport zmq --advertise-host ${NODE_IP} --kv-events on --kv-events-bind tcp://0.0.0.0:25557 --kv-snapshot-port 28801  2>&1 | (ulimit -f 4194304; exec cat > /maintainer/run/server.log)"
engine p1 2,3 P_ENV "ibv_devices > /maintainer/run/ibv_devices.txt 2>&1; python3 -m infera.engine.sglang --model-path /models/DeepSeek-V4.1-Flash --served-model-name deepseek-ai/DeepSeek-V4.1-Flash --host 0.0.0.0  --trust-remote-code --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --enforce-shared-experts-fusion  --fp8-gemm-backend aiter --cuda-graph-backend-prefill disabled --reasoning-parser auto --tool-call-parser auto  --tokenizer-backend fastokens --tokenizer-worker-num 2 --image-processor-backend pil --watchdog-timeout 3600 --enable-metrics --port 6300 --nccl-port 17700  --engine-info-bootstrap-port 26791 --disaggregation-mode prefill --disaggregation-transfer-backend mooncake --disaggregation-ib-device ionic_2  --disaggregation-bootstrap-port 28996 --enable-decoder-swa-bounded-replay --tensor-parallel-size 2 --data-parallel-size 2 --expert-parallel-size 2 --enable-dp-attention --enable-dp-lm-head --enable-dp-attention-local-control-broadcast --load-balance-method follow_bootstrap_room --mem-fraction-static 0.85 --chunked-prefill-size 65536 --swa-prefix-tails 12288 --schedule-policy shortest-prefill-first --max-running-requests 512 --cuda-graph-max-bs-decode 128 --mem-fraction-static 0.85 --swa-prefix-tails 2048 --chunked-prefill-size 32768 --enable-hierarchical-cache --hicache-ratio 1.5 --discovery-backend etcd --etcd-endpoint 127.0.0.1:23790 --request-transport http --kv-event-transport zmq --advertise-host ${NODE_IP} --kv-events on --kv-events-bind tcp://0.0.0.0:25565 --kv-snapshot-port 28802  2>&1 | (ulimit -f 4194304; exec cat > /maintainer/run/server.log)"
engine d0 4,5,6,7 D_ENV "ibv_devices > /maintainer/run/ibv_devices.txt 2>&1; python3 -m infera.engine.sglang --model-path /models/DeepSeek-V4.1-Flash --served-model-name deepseek-ai/DeepSeek-V4.1-Flash --host 0.0.0.0  --trust-remote-code --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --enforce-shared-experts-fusion  --fp8-gemm-backend aiter --cuda-graph-backend-prefill disabled --reasoning-parser auto --tool-call-parser auto  --tokenizer-backend fastokens --tokenizer-worker-num 2 --image-processor-backend pil --watchdog-timeout 3600 --enable-metrics --port 6200 --nccl-port 17600  --engine-info-bootstrap-port 26790 --disaggregation-mode decode --disaggregation-transfer-backend mooncake --disaggregation-ib-device ionic_2  --disaggregation-bootstrap-port 28999 --enable-decoder-swa-bounded-replay --tensor-parallel-size 4 --data-parallel-size 4 --expert-parallel-size 4 --enable-dp-attention --enable-dp-lm-head --enable-dp-attention-local-control-broadcast --load-balance-method follow_bootstrap_room --mem-fraction-static 0.85 --swa-prefix-tails 12288 --max-running-requests 1024 --cuda-graph-max-bs-decode 256 --mem-fraction-static 0.84 --swa-prefix-tails 0 --discovery-backend etcd --etcd-endpoint 127.0.0.1:23790 --request-transport http --kv-event-transport zmq --advertise-host ${NODE_IP} --kv-events off --no-enable-kv-events  2>&1 | (ulimit -f 4194304; exec cat > /maintainer/run/server.log)"
for port in 6100 6300 6200; do until curl -sf -m 5 "http://127.0.0.1:$port/health" > /dev/null; do sleep 15; done; done
# The source benchmarked only after the router's :8000/v1/workers listed decode, prefill and prefill.
docker run -d --rm --name dsv41rt-rt --network host --ulimit nofile=1048576:1048576 -v "$RUN_DIR:/maintainer/run" \
  -v "$MODEL_DIR:/models/DeepSeek-V4.1-Flash:ro" --entrypoint bash "$IMAGE" \
  -c "python3 -m infera.server --host 0.0.0.0 --port 8000 --router-backend rust --discovery-backend etcd --etcd-endpoint 127.0.0.1:23790  --request-transport http --kv-event-transport zmq --router-tokenizer-path /models/DeepSeek-V4.1-Flash --router-policy kv-aware --kv-prefill-overlap-weight 20 --kv-decode-overlap-weight 2 --session-affinity prefill --pd-prefill-guard-release completion --decode-input-demand on --decode-request-weight 1000000 --router-tokenize on > /maintainer/run/router.log 2>&1"
# Client (InferenceX AgentX, C768 FAST, 1200 s window) env from the same launcher:
# AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID=true
