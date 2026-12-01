#!/bin/bash
# P7 in-process container (n04-29). Usage: docker_run_p7.sh NAME ROCR   e.g. docker_run_p7.sh yihou-inproc-kvfmt-p7a 2,3
# = research/q20261130/kvfmt/results/docker_run_kvfmt.sh with the P7 overlay mounted ro, kit/attn/kvfmt ro, and all writable
# dirs (/out, /cache, /kvfmt_decode) under /data/yihou/moefix_20261130/kvfmt_decode. Every P6/P7 hunk is gated on
# SGLANG_DSV4_VLLM_KV_LAYOUT=1, so the same container without it is the V4 baseline. Deletes nothing.
set -euo pipefail
N=$1 G=$2
case "$N" in yihou-inproc-kvfmt-*) ;; *) echo "name must be yihou-inproc-kvfmt-*"; exit 2;; esac
B=/data/yihou/moefix_20261130; K=$B/kvfmt_decode; O=$K/p7_vllm_kvfmt_decode; S=/sgl-workspace/sglang/python/sglang
docker run -d --name "$N" --label owner=yihou --label kit=inproc_bench --device /dev/kfd --device /dev/dri --group-add video \
 --ipc host --pid host --network host --shm-size 64g --security-opt seccomp=unconfined --security-opt label=disable \
 --cap-add SYS_PTRACE --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 \
 -e SGLANG_HIP_FP4_INDEXER_ROWGROUP=1 -e TORCH_BLAS_PREFER_HIPBLASLT=1 -e SGLANG_SHARED_EXPERT_TP1=1 -e SGLANG_AITER_CAPTURE_COPY_IN=1 \
 -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor -e PYTHONUNBUFFERED=1 -e PYTHONNOUSERSITE=1 -e TRITON_HIP_USE_ASYNC_COPY=0 \
 -e SGLANG_CUDA_COREDUMP_BEFORE_CRASH=0 -e HOME=/cache/home -e ROCM_QUICK_REDUCE_QUANTIZATION=INT8 -e HF_HOME=/cache/hf \
 -e SGLANG_USE_ROCM700A=0 -e SGLANG_HIP_DSV41_INDEX_K_PAGE8=1 -e XDG_CACHE_HOME=/cache/xdg -e TRITON_CACHE_DIR=/cache/triton \
 -e SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=shared -e SGLANG_PYSPY_DUMP_BEFORE_CRASH=0 -e TMPDIR=/cache/tmp -e VLLM_CACHE_ROOT=/cache/vllm \
 -e SGLANG_OPT_HIP_FLYDSL_MXFP8=1 -e SGLANG_DP_SHARED_EXPERT_LOCAL=1 -e SGLANG_DP_USE_REDUCE_SCATTER=1 -e ROCR_VISIBLE_DEVICES=$G \
 -e SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=true -e HSA_NO_SCRATCH_RECLAIM=0 -e GPU_MAX_HW_QUEUES=5 -e SGLANG_DP_USE_GATHERV=1 \
 -e SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1 -e AITER_JIT_DIR=/cache/aiter_jit \
 -v $B/kit:/kit:ro -v $K/work:/out -v $K/cache_sgl:/cache -v $B/attn:/attn:ro -v $B/kvfmt:/kvfmt:ro -v $K:/kvfmt_decode \
 -v $B/models/DeepSeek-V4.1-Flash:/models/DeepSeek-V4.1-Flash:ro \
 -v $O/deepseek_v4_backend_hip_radix.py:$S/srt/layers/attention/deepseek_v4_backend_hip_radix.py:ro \
 -v $O/p4_vsmla:$S/srt/layers/attention/p4_vsmla:ro \
 -v $O/deepseek_v4.py:$S/srt/models/deepseek_v4.py:ro \
 -v $O/deepseek_v4_memory_pool.py:$S/srt/mem_cache/deepseek_v4_memory_pool.py:ro \
 -v $O/pool_configurator.py:$S/srt/model_executor/pool_configurator.py:ro \
 -v $O/fused_qk_norm_rope_store.py:$S/kernels/ops/attention/fused_qk_norm_rope_store.py:ro \
 -v $O/memory_pool_host.py:$S/srt/mem_cache/memory_pool_host.py:ro \
 --entrypoint sleep lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111 infinity
