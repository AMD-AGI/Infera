# arm ${WIKI_PATH_004}
# c15 (11-30, cluster B) = c14 with the prefill MoE dispatch handing the all-gathered MXFP4 (+ E8M0) straight to the a4w4
# experts (instr/p_fp4_passthrough.py) instead of p_fp4_dispatch2's dequant -> aiter requant: aiter's prequantized
# branch only sorts the scales (mxfp4_moe_sort_hip). MoE layer at 16k tokens/rank, chunked K=3: 5.65 -> 5.40 ms
# (-0.26 ms, ~-11 ms per full 43-layer prefill step), -260 MiB peak (scripts/p_fp4_passthrough_test.py).
# NUMERICS CHANGE: instr/mxfp4_dequant.py decodes FP4 code 3 (1.5) as 2.0, so c8..c14 fed the prefill experts inflated
# activations (12.6% of values +33%); c15 gives them the correctly decoded Triton quant (MoE output 0.14 rel. away
# from c14's). Run with GATE=1. EXTRA_INSTR: replace p_fp4_dispatch2 (and mxfp4_dequant) with p_fp4_passthrough, e.g.
# "p_fp4_passthrough mxfp4_quant_rt p_fp8_combine fp8_combine_g d_fp8_dispatch p_moe_chunk2".
source ${WIKI_PATH_001}
_p=(); for _e in "${P_ENV_X[@]}"; do [[ $_e == VPD_P_FP4_DISPATCH=* || $_e == VPD_P_FP4_DISPATCH2=* ]] || _p+=("$_e"); done; P_ENV_X=("${_p[@]}")
P_ENV_X+=(VPD_P_FP4_PASSTHROUGH=1)

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_005}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_006} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
P_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_007}","torch_profiler_with_stack":false}')
D_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_008}","torch_profiler_with_stack":false}')
