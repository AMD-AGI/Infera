# k01 (12-02, crusoe; "k" = arms added on crusoe, so names never collide with AUS's c3x) = c30 + prefill
# shortest-prefill-first admission with the UMBP lookahead (instr/p_spf.py, VPD_P_SPF=1 VPD_P_SPF_LOOKAHEAD=1).
# e03 (c28, SPF without lookahead) never reordered: the UMBP hit is unknown while a request waits (known 0 / unknown ~630k);
# the lookahead submits the UMBP lookup when a request enters the window, so the sort key exists. Expect: lower mean P
# queue time / TTFT p50 at c896 (P queue mean 34) -> closed-loop throughput; watch p_spf stats (known > 0, reorders),
# la_* counters, "batch_exists got no reply within 1s" warnings, TTFT p90 (starvation guard VPD_P_SPF max wait).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c30-dmnbt-np.sh
[[ " ${EXTRA_INSTR:-} " == *" p_spf "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} p_spf"
P_ENV_X+=(VPD_P_SPF=1 VPD_P_SPF_LOOKAHEAD=1)
