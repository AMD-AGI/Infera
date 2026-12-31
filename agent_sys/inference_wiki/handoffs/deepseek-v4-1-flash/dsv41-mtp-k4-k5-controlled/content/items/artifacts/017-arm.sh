# arm ${WIKI_PATH_026}
# c17 (11-30, cluster B) = c15 + DSpark draft length 4 with the committed golden AL for it (thinking_on k=4: 3.26; InferenceX
# infx/golden_al_distribution/deepseek-v4.1-flash__dspark__native__probabilistic-block.yaml; PR_REVIEW_CHECKLIST allows
# any supported draft length with its golden AL). Decode verifies 5 instead of 6 tokens per request per step; decode is
# the limit (step ~20 ms + 0.29 ms x requests), so the per-request cost should drop by the share that scales with tokens.
# Kit: engine/leg.sh SPEC_K (both legs), GOLDEN_AL (decode synthetic AL; agentx.sh records it as SIMULATE_ACC_LEN).
# Run with GATE=1 (the accuracy gate verifies with real block rejection at k=4).
source ${WIKI_PATH_001}
export SPEC_K=4 GOLDEN_AL=3.26

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_027}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_028} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
P_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_029}","torch_profiler_with_stack":false}')
D_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_030}","torch_profiler_with_stack":false}')
