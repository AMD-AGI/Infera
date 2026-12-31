# u16 arm, resolved: the source's u16 arm sources the u13 arm, which sources the u12 arm (derived from Infera 0462ce11e5,
# the three arm files flattened in that order; site paths replaced by variables). The deployment kit's leg script sources
# this file: P_ARGS_X / D_ARGS_X are vLLM args appended last on the prefill / decode leg, P_ENV_X / D_ENV_X the engine
# environment, UMBP_EXTRA_JSON extra members of the prefill's UMBP connector config, EXTRA_MOUNTS container mounts.
#   DMOE_DIR      directory of the decode routed-MoE table a4map4096to2048s (tuned_fmoe.csv; not shipped here)
#   OVERLAY_U16   the ten vLLM overlay files at their package paths (vllm/...), written by build_overlay_u16.sh
#   OVERLAY_ROPE  the two aiter overlay files sparse_mla.py and sparse_mla_fp8.py, written by build_overlay_u16.sh
# u12 arm: every earlier instrumented change as an upstream PR commit in the image, switched on by its own option.
UMBP_EXTRA_JSON='"lookup_prefetch_limit":8'
SPEC_K=2 GOLDEN_AL=2.43 D_PSI=2 PREFILL_GMU=0.93 DECODE_GMU=0.945
P_ARGS_X=(--compilation-config '{"cudagraph_mode":"NONE"}' --max-num-batched-tokens 32768
          --scheduling-policy shortest_prefill_first)
D_ARGS_X=(--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' --max-num-batched-tokens 4096
          --max-cudagraph-capture-size 2304 --max-num-seqs 512)
_common=(VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536
         ROCPROFILER_REGISTER_ENABLED=0 VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1
         VLLM_MOE_AG_RS_FP8_COMBINE=${FP8_COMBINE:-1} VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS=1024
         VLLM_AUX_STREAM_HIGH_PRIORITY=1 VLLM_ROCM_UVA_HIP_VMM=1)
P_ENV_X=("${_common[@]}" VLLM_ROCM_MOE_SPLIT_AG_RS=1 VLLM_ROCM_MOE_SPLIT_AG_RS_CHUNKS=3
         VLLM_ROCM_MOE_SPLIT_AG_RS_MIN_TOKENS=4096 VLLM_ROCM_MOE_SPLIT_AG_RS_SHARED_EXPERTS=1)
D_ENV_X=("${_common[@]}" AITER_CONFIG_FMOE=$DMOE_DIR/tuned_fmoe.csv)
EXTRA_MOUNTS="${EXTRA_MOUNTS:-} $DMOE_DIR:$DMOE_DIR:ro"
EXTRA_INSTR=""
export SPEC_K GOLDEN_AL D_PSI PREFILL_GMU DECODE_GMU EXTRA_MOUNTS EXTRA_INSTR
# u13 arm: prefill long-prefill threshold.
P_ARGS_X+=(--long-prefill-token-threshold 8192)
# u16 arm: the u16 vLLM overlay (image PR stack + fused Q RoPE + FP8 combine follow-up + decode MoE combine overlap)
# over the editable vLLM checkout, the fused-Q-RoPE aiter files, and the decode-only combine overlap.
for _p in _aiter_ops.py envs.py distributed/device_communicators/all2all.py distributed/device_communicators/fp8_combine.py \
    distributed/device_communicators/pynccl.py model_executor/layers/fused_moe/experts/rocm_aiter_moe.py \
    model_executor/layers/fused_moe/modular_kernel.py model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py \
    models/deepseek_v41/amd/rocm.py models/deepseek_v4/amd/rocm.py; do
    EXTRA_MOUNTS="$EXTRA_MOUNTS $OVERLAY_U16/vllm/$_p:/opt/vllm/vllm/$_p:ro"
done
_ad=/usr/local/lib/python3.14/dist-packages/aiter/ops/triton
EXTRA_MOUNTS="$EXTRA_MOUNTS $OVERLAY_ROPE/sparse_mla.py:$_ad/attention/sparse_mla.py:ro"
EXTRA_MOUNTS="$EXTRA_MOUNTS $OVERLAY_ROPE/sparse_mla_fp8.py:$_ad/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py:ro"
export EXTRA_MOUNTS
D_ENV_X+=(VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS=2)
