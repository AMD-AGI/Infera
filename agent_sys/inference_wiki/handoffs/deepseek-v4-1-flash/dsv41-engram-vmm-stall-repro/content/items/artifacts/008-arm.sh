# arm ${WIKI_PATH_002}
# R4: R1 plus FP4 activations in prefill's MoE (a4w4 instead of the default a8w4; VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4,
# an opt-in validated for deepseek_v41 in vLLM). MoE GEMMs are 26% of prefill GPU time and MI355X runs FP4 MFMA at
# twice the FP8 rate. Decode keeps a8w4. Numerics change, so this arm runs the accuracy gate (GATE=1).
# shellcheck disable=SC1091
source ${WIKI_PATH_001}
P_ENV_X+=(VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1)

# pipeline_hang2 diagnostics
P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_007}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_008})
P_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_009}","torch_profiler_with_stack":false}')
D_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_010}","torch_profiler_with_stack":false}')
