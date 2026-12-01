# c30 (12-01, AUS) = c22 + decode --max-num-batched-tokens 4096 (kit default 16384): a decode step carries at most ~2,000
# tokens at k=4, so most of the 16k activation budget reserved by the profiling run is wasted; the memory goes to decode
# KV, the limit past c832 (vllm-feature-survey #2). Same change as c19 / c21, on the c22 base.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c22-noprof-pd.sh
D_ARGS_X+=(--max-num-batched-tokens 4096)
