# c22 (12-01, AUS) = c20 + rocprofiler-sdk also kept out of the PREFILL workers (ROCPROFILER_REGISTER_ENABLED=0).
# analysis/decode-deadlock.zh-CN.md: with rocprofiler registered, every HW queue is a ROCr InterceptQueue whose ring
# drops the queue priority -- so prefill's high-priority aux stream (shared experts, AUX_PRIO) and p_moe_chunk2's
# high-priority comm stream may never have been prioritised, one candidate reason why the chunk overlap gave -2% in the
# engine vs 6-8% in the microbenchmark. Cost: no GPU kernel traces from the prefill torch profiler either (PROFILE_AT=0).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c20-dfix.sh
P_ENV_X+=(ROCPROFILER_REGISTER_ENABLED=0)
