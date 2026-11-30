# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c10-pgemm2.sh
# c10 (11-30, AUS) = c9 + prefill MoE stage-2 kernel t64x256x128_atomic_sbm128_sp201 instead of aiter's tuned
# t128x128x128_atomic_sbm128 for the 16384 / 32768 token buckets (instr/p_gemm2_variant.py; analysis/gemm2-variants.zh-CN.md:
# gemm2 alone x1.04-1.09 at 12k-32k tokens, whole fused_moe -2%, ~0.5-1% of prefill time; output diff = atomic-order noise).
# Needs EXTRA_INSTR += p_gemm2_variant. Check the prefill log for "[p_gemm2_variant] patched" and the profile for
# gemm2_..._bm64_bn256_..._spart2x1.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c9-pmoechunk2.sh
P_ENV_X+=(VPD_P_GEMM2_VARIANT=1)

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/b03-c10-c800-n10/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/b03-c10-c800-n10/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
P_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/b03-c10-c800-n10/trace-p","torch_profiler_with_stack":false}')
D_ARGS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/b03-c10-c800-n10/trace-d","torch_profiler_with_stack":false}')
