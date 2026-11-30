# c11 (11-30, AUS) = c10 + prefill without CUDA graphs (P KV 75.9 -> 88.4 GiB, as c2) — run with UMBP_GB=800.
# a08 (c8 @ c832) vs a07 (c768): GPU local hits 70.4% -> 61.6%, recompute per request +13.7% (5,320 -> 6,050 tokens),
# which ate the prefill's headroom. At c768 more GPU KV did nothing (a03), at c832 the prefix cache is the constraint:
# this arm adds capacity at both tiers so the peak can move past c768.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c10-pgemm2.sh
P_ARGS_X=(--compilation-config '{"cudagraph_mode":"NONE"}')
