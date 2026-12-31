90: **DP balance refit** (a42 per-step log, regression of step time on the busiest rank's request count / context, 19,067 steps): step time ≈ 27.5 ms + **0.592 ms / request + 0.83 ms / million context tokens** (in a3 it was 0.74 / 3.9; the context term dropped about 5× because of the MXFP4 indexer and Triton top-k).
91: With the new coefficients the DP imbalance is about 0.79 ms / step, almost entirely from request count (busiest by cost = busiest by request count in 96% of cases), **W 14 leans too far toward KV** → **a43** (<allocation>) = a42 configuration, `S_KV_W=5`, configuration change only.
880: ### Cost of DP imbalance (`scripts/dp_imbalance.py`, 11-23 22:05)
881: 
882: With the coefficients of the a3 step-time fit, the cost of each rank per step = 0.74 × request count + 3.9 × context (M); the FULL records of the 4 ranks are matched by time into global steps, and "costliest rank − mean" is computed:
883: 
884: | | Extra per step (ms) | of which request-count part | of which context part | Request count max − mean | Context max − mean |
885: |---|---|---|---|---|---|
886: | a2 (router picks rank) | 2.95 | 2.46 | 0.49 | 3.49 | 0.24 M |
887: | a3 (vLLM balances by waiting + running) | **1.86** | 1.02 | 0.83 | 1.73 | 0.30 M |
888: 
889: - a2 → a3 saves about 1.1 ms / step (about 2.3%), in the same direction as a3's ITL −0.6 ms. a3's balancing evened out request counts, but the context imbalance actually grew (0.49 → 0.83 ms).
890: - Perfect balance could save at most about 1.9 ms / step more (about 4%); KV-aware balancing (a5) targets the context part (about 0.8 ms, about 1.8%), and what is realistically attainable is estimated at around 1%.
891:   a5's weight 14: in a3 the context max − mean of 0.30 M ≈ 0.10 of KV usage × 14 ≈ 1.4 requests, the same order of magnitude as the request-count 1.7, so the two terms are roughly equally weighted.
917: ## 0.004 a3 score: 52,144 tok/s/GPU (a2 + decode DP engine balancing, +1.1% vs a2 on the same node, 11-23 18:36, single run)
918: 
919: 306707, node-001, `once/p4d4-a3-dplb.sh` (a2 configuration + `INFERA_VLLM_DP_ENGINE_LB=1`, scored without a gate: only routing changes, computation untouched). Results `results/a3/`.
920: 
921: | | a2 | **a3 (+ DP balancing)** | sglang P4D4 C104 |
922: |---|---|---|---|
923: | tok/s/GPU | 51,572 | **52,144** | 53,351 (about 52.5k without PTPC) |
924: | Steady state from 300 s / 300–1800 s | 54,120 / 56,250 | 54,699 / 56,107 | — |
925: | req/s / done / dropped | 3.411 / 12,377 / 8 | 3.471 / 12,590 / 11 | 3.469 / 12,582 / 1 |
926: | ITL p50 / p90 (ms) | 16.2 / 17.9 | **15.6 / 17.0** | 14.3 / 16.4 |
927: | TTFT p50 / p90 / mean (s) | 2.64 / 7.59 / 4.10 | 2.76 / 9.27 / 4.68 | 4.20 / 9.23 / 5.65 |
928: | Busiest rank running p50 / p90; busiest / mean p50 | 18 / 26; 1.28 | **16 / 22; 1.13** | — |
929: | decode KV max p50; samples with any rank > 95% | 0.94; 42% | 0.96; 53% | — |
930: 
931: - Balancing takes effect: the busiest rank's median request count dropped from 18 to 16 (mean per rank 14–14.5 unchanged), FULL step median 48 → 47 ms, ITL p50 −0.6 ms (−3.7%).
932:   Mainline m14 (same switch, 1800 s) was also +1.3%, both in the same direction; but +1.1% is still within single-run variation, **to be repeated**.
933: - Cost: KV fuller (samples > 95%: 42% → 53%), slightly more decode waiting, TTFT p90 7.59 → 9.27 s; throughput is still a net gain.
