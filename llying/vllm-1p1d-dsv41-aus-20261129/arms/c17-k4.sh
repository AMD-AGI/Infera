# c17 (11-30, AUS) = c15 + DSpark draft length 4 with the committed golden AL for it (thinking_on k=4: 3.26; InferenceX
# infx/golden_al_distribution/deepseek-v4.1-flash__dspark__native__probabilistic-block.yaml; PR_REVIEW_CHECKLIST allows
# any supported draft length with its golden AL). Decode verifies 5 instead of 6 tokens per request per step; decode is
# the limit (step ~20 ms + 0.29 ms x requests), so the per-request cost should drop by the share that scales with tokens.
# Kit: engine/leg.sh SPEC_K (both legs), GOLDEN_AL (decode synthetic AL; agentx.sh records it as SIMULATE_ACC_LEN).
# Run with GATE=1 (the accuracy gate verifies with real block rejection at k=4).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c15-pfp4pass.sh
export SPEC_K=4 GOLDEN_AL=3.26
