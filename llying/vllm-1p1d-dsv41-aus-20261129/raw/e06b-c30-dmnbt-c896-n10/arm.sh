# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c30-dmnbt-np.sh
# c30 (12-01, AUS) = c22 + decode --max-num-batched-tokens 4096 (kit default 16384): a decode step carries at most ~2,000
# tokens at k=4, so most of the 16k activation budget reserved by the profiling run is wasted; the memory goes to decode
# KV, the limit past c832 (vllm-feature-survey #2). Same change as c19 / c21, on the c22 base.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c22-noprof-pd.sh
D_ARGS_X+=(--max-num-batched-tokens 4096)

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/e06b-c30-dmnbt-c896-n10/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/e06b-c30-dmnbt-c896-n10/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
