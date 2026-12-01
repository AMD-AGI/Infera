# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c22-noprof-pd.sh
# c22 (12-01, AUS) = c20 + rocprofiler-sdk also kept out of the PREFILL workers (ROCPROFILER_REGISTER_ENABLED=0).
# analysis/decode-deadlock.zh-CN.md: with rocprofiler registered, every HW queue is a ROCr InterceptQueue whose ring
# drops the queue priority -- so prefill's high-priority aux stream (shared experts, AUX_PRIO) and p_moe_chunk2's
# high-priority comm stream may never have been prioritised, one candidate reason why the chunk overlap gave -2% in the
# engine vs 6-8% in the microbenchmark. Cost: no GPU kernel traces from the prefill torch profiler either (PROFILE_AT=0).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c20-dfix.sh
P_ENV_X+=(ROCPROFILER_REGISTER_ENABLED=0)

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/e02-c22-noprof-c832-n01/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/e02-c22-noprof-c832-n01/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
