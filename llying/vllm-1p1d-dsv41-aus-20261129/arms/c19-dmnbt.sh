# c19 (12-01, AUS) = c17 (k=4) + decode --max-num-batched-tokens 4096 (kit default 16384 on both legs). A decode step
# carries at most ~2,000 tokens (≤ ~400 requests x 5 at k=4; FULL graphs to 1,728), so the 16k activation budget the
# profiling run reserves is mostly wasted; the freed memory goes to decode KV, the limit past c832 (vllm-feature-survey #2).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c17-k4.sh
D_ARGS_X+=(--max-num-batched-tokens 4096)
