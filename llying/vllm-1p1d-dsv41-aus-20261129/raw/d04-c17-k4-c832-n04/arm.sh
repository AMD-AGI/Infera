# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c17-k4.sh
# c17 (11-30, AUS) = c15 + DSpark draft length 4 with the committed golden AL for it (thinking_on k=4: 3.26; InferenceX
# infx/golden_al_distribution/deepseek-v4.1-flash__dspark__native__probabilistic-block.yaml; PR_REVIEW_CHECKLIST allows
# any supported draft length with its golden AL). Decode verifies 5 instead of 6 tokens per request per step; decode is
# the limit (step ~20 ms + 0.29 ms x requests), so the per-request cost should drop by the share that scales with tokens.
# Kit: engine/leg.sh SPEC_K (both legs), GOLDEN_AL (decode synthetic AL; agentx.sh records it as SIMULATE_ACC_LEN).
# Run with GATE=1 (the accuracy gate verifies with real block rejection at k=4).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c15-pfp4pass.sh
export SPEC_K=4 GOLDEN_AL=3.26

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/d04-c17-k4-c832-n04/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/d04-c17-k4-c832-n04/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
P_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/d04-c17-k4-c832-n04/trace-p","torch_profiler_with_stack":false}')
D_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/d04-c17-k4-c832-n04/trace-d","torch_profiler_with_stack":false}')
