# k11 (12-03, crusoe) = k10 + DSpark draft length 4 -> 3 with the golden AL for k=3 (InferenceX golden_al_distribution
# deepseek-v4.1-flash__dspark__native__probabilistic-block.yaml, thinking_on: 3 -> 2.90; 4 -> 3.26). PR_REVIEW_CHECKLIST
# allows any supported draft length with that length's golden AL. AUS (d04/d05) chose k=4 on the old decode cost
# (19.6 + 0.258 ms x reqs). With k08 (all decode steps graphed) the cost became ~31.8 + 0.194 ms x reqs (v3-018 c928);
# per-request cost scales ~with tokens (k5 -> k4 slope ratio 0.85 vs token ratio 0.83) -> k=3 (4 tokens / request) estimate:
# step ~84.6 ms at 340 requests, dt / AL 29.2 vs 30.0 ms per token (k=4) -> ~+3% decode throughput and interactivity.
# Graph cap 2304 tokens covers 576 requests at k=3. Acceptance gate: GATE=1 (gsm8k, needle) + golden AL in decode.log.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/k10-k09-k08.sh
export SPEC_K=3 GOLDEN_AL=2.90
