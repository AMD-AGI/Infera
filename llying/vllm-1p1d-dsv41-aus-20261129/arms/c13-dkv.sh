# c13 (11-30, AUS) = c11 + decode gpu-memory-utilization 0.95 -> 0.97 (+~5.8 GiB KV per decode rank, ~+7%).
# b05 (c11 @ c864): decode KV p90 0.998, capacity waiting ~7, 8-9 preemptions -> the decode KV is the limit past c832.
# Numerics unchanged. Run with UMBP_GB=800 (as c11).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c11-cap.sh
export DECODE_GMU=0.97
