#!/usr/bin/env bash
# Real-engine reproduction for p_moe_chunk / p_moe_chunk2: DP2 prefill-like vllm serve of DSV4.1-Flash on GPUs 6,7 (HIP
# order), env/args as logs/a05-c7-c768/prefill.cmd minus KV connectors / UMBP / profiler, max-model-len 140000, then
# long prompts (scripts/moe_chunk2_prompts.py). Usage (on the node):
#   bash scripts/moe_chunk2_engine_repro.sh <name> <p_moe_chunk|p_moe_chunk2> [GPUS=6,7] [PORT=31900]
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
NAME=${1:?name}; MOD=${2:?mod}; GPUS=${GPUS:-6,7}; PORT=${PORT:-31900}
IMAGE=${IMAGE:-infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2}
LOG=$W/logs/mchk-$NAME; mkdir -p "$LOG"
SP=/usr/local/lib/python3.12/dist-packages
mnt=(); for m in aux_prio p_fp4_dispatch p_fp8_combine $MOD; do mnt+=(-v "$W/instr/$m.py:$SP/$m.py:ro" -v "$W/instr/$m.pth:$SP/$m.pth:ro"); done
mnt+=(-v "$W/instr/mxfp4_dequant.py:$SP/mxfp4_dequant.py:ro")
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
CTR=lyl-mchk-$NAME
docker rm -f "$CTR" >/dev/null 2>&1
docker run -d --name "$CTR" --device /dev/kfd --device /dev/dri "${gids[@]}" --network host --ipc host --shm-size 64g \
  --ulimit memlock=-1 --cap-add IPC_LOCK --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  -v /perf_apps:/perf_apps "${mnt[@]}" \
  -e HIP_VISIBLE_DEVICES=$GPUS -e CUDA_VISIBLE_DEVICES=$GPUS \
  -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_MOE=1 -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE \
  -e AITER_TRITON_LOG_LEVEL=ERROR -e VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True -e VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
  -e OMP_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 -e VLLM_HOST_IP=127.0.0.1 -e VLLM_PORT=40500 -e VLLM_DP_MASTER_PORT=29611 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e PYTHONHASHSEED=0 -e PYTHONFAULTHANDLER=1 \
  ${PRELOAD:+-e LD_PRELOAD=$PRELOAD} \
  -e VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 -e VLLM_ROCM_ENGRAM_HIP_VMM=1 -e VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 \
  -e VPD_P_FP4_DISPATCH=1 -e VPD_P_FP8_COMBINE=1 -e VPD_P_MOE_CHUNKS=${K:-3} -e AUX_STREAM_PRIORITY=1 \
  -e VPD_P_MOE_CHUNK_LOG_EVERY=${LOG_EVERY:-430} \
  --entrypoint python3 "$IMAGE" -m vllm.entrypoints.cli.main serve /perf_apps/data/models/DeepSeek-V4.1-Flash \
  --host 0.0.0.0 --port $PORT --served-model-name dsv41 --language-model-only --tokenizer-mode deepseek_v41 \
  --moe-backend aiter --gpu-memory-utilization 0.95 \
  --attention-config '{"indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}' --block-size 128 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false}' \
  --max-model-len 140000 --tensor-parallel-size 1 --data-parallel-size 2 --data-parallel-rpc-port 29710 \
  --engram-config '{"cpu_offload":true}' --max-cudagraph-capture-size 1024 --max-num-batched-tokens 16384 \
  --kv-cache-dtype fp8_e4m3 --compilation-config '{"decode_cudagraph_capture_request_sizes":[]}' >/dev/null
echo "started $CTR, log via docker logs"
