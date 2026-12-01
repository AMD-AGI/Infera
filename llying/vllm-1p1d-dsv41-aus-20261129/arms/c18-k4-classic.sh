# c18 (12-01, AUS) = c17 (k=4) with decode back on the classic HIP graph executor (the c11 setting) for the experiment
# rounds: the segmented executor (c14) deadlocked decode in 2 of 6 rounds (d02 execute_dummy_batch, d05 sample_tokens),
# each costing ~40 min of redeploy. Classic costs ~4.3 ms per decode step (~2% e2e) but the same for every candidate,
# so A/B comparisons hold; the final best configuration is re-measured on the segmented executor (c17).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c17-k4.sh
D_ENV_X+=(DEBUG_HIP_GRAPH_CLASSIC_PATH=1)
