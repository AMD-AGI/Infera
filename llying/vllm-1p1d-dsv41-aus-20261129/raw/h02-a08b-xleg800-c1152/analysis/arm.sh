# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/a08b-k39-engramxleg-umbp800.sh
# a08b (12-06, AUS) = a08 with UMBP 800 GB (g03's pool): isolates the cost of one shared Engram copy (decode reads it
# from the prefill socket; prefill's own lookups unchanged) from the pool-size gain. Compare with a05 (g03) at c1152:
# throughput, D ITL / TPOT, P full-step time; card1 GTT should drop by ~189 GiB (1,134 -> ~945).
A08_UMBP_GB=800
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/a08-k39-engramxleg.sh

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/h02-a08b-xleg800-c1152/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/h02-a08b-xleg800-c1152/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
