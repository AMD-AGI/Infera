# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c14-dseg.sh
# c14 (11-30, AUS) = c11 without DEBUG_HIP_GRAPH_CLASSIC_PATH on decode (back to HIP's default segmented graph executor).
# The classic executor was the workaround for the decode DP2 deadlock (crusoe LESSONS 1: ~1 in 4-5 runs hung in the AgentX
# warmup without it) and costs ~2.7 ms per decode step. Decode is now the limit (b04/b05), so the 2.7 ms (~3% of a ~96 ms
# step) should show end to end. A deadlock kills decode after 300 s and the pipeline redeploys and repeats AgentX.
# The abrt crash shim stays. Run with UMBP_GB=800.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c11-cap.sh
_d=(); for _e in "${D_ENV_X[@]}"; do [[ $_e == DEBUG_HIP_GRAPH_CLASSIC_PATH=* ]] || _d+=("$_e"); done; D_ENV_X=("${_d[@]}")

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/b08-c14-dseg-c864-n10/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/b08-c14-dseg-c864-n10/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
P_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/b08-c14-dseg-c864-n10/trace-p","torch_profiler_with_stack":false}')
D_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/b08-c14-dseg-c864-n10/trace-d","torch_profiler_with_stack":false}')
