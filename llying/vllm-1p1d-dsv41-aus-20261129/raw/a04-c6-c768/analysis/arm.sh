# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c6-dcomm8.sh
# c6 (11-29, AUS) = c1 + decode MoE communication in FP8 both ways, inside CUDA graphs too:
#   dispatch: instr/d_fp8_dispatch.py all-gathers MXFP8 (aiter's own per-1x32 e8m0 quant, applied before the gather;
#             the experts take it as is) -> stage-1 inputs byte-identical to the bf16 path, ~6.7 ms per step;
#   combine:  instr/fp8_combine_g.py FP8 send/recv instead of the bf16 reduce-scatter (relative error ~1.7-2%), ~6.5 ms.
# Both tested on graphs (scripts/d_fp8_dispatch_test.py, fp8_combine_g_test.py); together ~13 ms of a ~100 ms decode step.
# c2 (prefill without graphs) is NOT in this chain (a03: -1.5%). Run with GATE=1 and
# EXTRA_INSTR="p_fp4_dispatch mxfp4_dequant p_fp8_combine fp8_combine_g d_fp8_dispatch".
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c1-dshexp.sh
D_ENV_X+=(VPD_FP8_COMBINE_G=1 VPD_D_FP8_DISPATCH=1)

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/a04-c6-c768/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/a04-c6-c768/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
P_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/a04-c6-c768/trace-p","torch_profiler_with_stack":false}')
D_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/a04-c6-c768/trace-d","torch_profiler_with_stack":false}')
