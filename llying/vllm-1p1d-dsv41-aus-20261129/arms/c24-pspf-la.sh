# c24 (12-01, AUS) = c23 + UMBP lookahead for the SPF sort (VPD_P_SPF_LOOKAHEAD=1, instr/p_spf.py): up to
# VPD_P_SPF_LA_PER_STEP window requests per step get their UMBP lookup submitted early on the connector's own lookup
# executor; the admission call reuses the pending result (no extra RPC), results older than VPD_P_SPF_LA_TTL_S are
# dropped. Cost: lookups move ahead of admission on the single standalone gRPC call thread -- watch "batch_exists got no
# reply within 1s" warnings in prefill.log and P scheduler step time; stats "la_submit / la_peek / la_expired / la_wait".
# Stale-hit risk (lookup -> load race, vllm#70360): P runs kv_load_failure_policy=recompute, so a failed load
# recomputes; count "load fail" / recompute lines vs c23.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c23-pspf.sh
P_ENV_X+=(VPD_P_SPF_LOOKAHEAD=1)
