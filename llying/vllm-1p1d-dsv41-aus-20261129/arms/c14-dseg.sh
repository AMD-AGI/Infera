# c14 (11-30, AUS) = c11 without DEBUG_HIP_GRAPH_CLASSIC_PATH on decode (back to HIP's default segmented graph executor).
# The classic executor was the workaround for the decode DP2 deadlock (crusoe LESSONS 1: ~1 in 4-5 runs hung in the AgentX
# warmup without it) and costs ~2.7 ms per decode step. Decode is now the limit (b04/b05), so the 2.7 ms (~3% of a ~96 ms
# step) should show end to end. A deadlock kills decode after 300 s and the pipeline redeploys and repeats AgentX.
# The abrt crash shim stays. Run with UMBP_GB=800.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c11-cap.sh
_d=(); for _e in "${D_ENV_X[@]}"; do [[ $_e == DEBUG_HIP_GRAPH_CLASSIC_PATH=* ]] || _d+=("$_e"); done; D_ENV_X=("${_d[@]}")
