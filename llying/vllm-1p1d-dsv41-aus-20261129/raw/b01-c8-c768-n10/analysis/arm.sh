# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c8-pfp4rt.sh
# c8 (11-29, AUS) = c6 with the prefill FP4 dispatch quantizing through a runtime-M copy of aiter's MXFP4 quant kernel
# (instr/p_fp4_dispatch2.py + mxfp4_quant_rt.py) instead of aiter's, whose row count is a tl.constexpr: every new prefill
# token count cost a ~110 ms Triton compile (scripts/mxfp4_quant_rt_test.py: 109 ms per new M vs 0.09 ms; bit-exact),
# ~16% of prefill GPU time idle in a04's profile. Numerics identical. Run with EXTRA_INSTR "p_fp4_dispatch2 mxfp4_quant_rt"
# in place of "p_fp4_dispatch".
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c6-dcomm8.sh
P_ENV_X=("${P_ENV_X[@]/VPD_P_FP4_DISPATCH=1/VPD_P_FP4_DISPATCH2=1}")

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/b01-c8-c768-n10/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/b01-c8-c768-n10/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
P_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/b01-c8-c768-n10/trace-p","torch_profiler_with_stack":false}')
D_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/b01-c8-c768-n10/trace-d","torch_profiler_with_stack":false}')
