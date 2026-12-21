# GLM-5.2 vLLM engine dp rank selection

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:load-balance` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `model:glm-5-2` `moe:routed` `parallelism:dp` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Retain the completed original experiment and corresponding control for the stated observation.

## Run and environment

GLM-5.2 vLLM v0.34, MI355X P4D4 DP4 decode, Nov 23, C104, 3600s. Original route-based rank selection vs vLLM local engine rank balancing.

Original run identities: `a2`, `a3`, `f1`, `f2`, `m14`, `J3`.

## Results

a2→a3 same-node C104: busiest/mean rank running p50 1.28→1.13, busiest running p50 18→16, FULL step median48→47ms, ITL p50 16.2→15.6ms (−3.7%), p90 17.9→17.0ms. Fitted busiest-rank imbalance 2.95→1.86ms/step. Whole score 51,572→52,144 (+1.1%) within noise. U28 additional f1 measured request-balance improvement (1.19/1.40) but net score −0.8% with 4% less KV.

Comparison: Exact a3 = a2 + INFERA_VLLM_DP_ENGINE_LB=1, same node and unchanged arithmetic; no new numeric gate per original policy. f1/f2/J3 confirm rank-balance effect on earlier configs; full score results mixed and m14 cross-node.

Validation: a2 independent real gate smoke6/6 GSM8K197/200 needle32/32 long31/32 AL3.455. U28 Python 3058/3054 passed and vLLM0.34 in-container DP identity tests4/4, verified routing header behavior. a3 3600s full score, 12,590 completed /11 dropped, original routing-only gate inheritance. Source explicitly defaults knob off for mixed E2E behavior.

## Reproduction

Use the producing Task with the pinned engine, model and workload indicated by this record. Inspect the retained launch/configuration, measurement assets and corresponding source manifest. Resolve each `WIKI_PATH_*` placeholder and anonymized endpoint for the authorized deployment. Repeat the stated comparison and its applicable correctness checks.

## Limitations

Original measured operation and its necessary controls within the stated validation boundary.


## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [002-p4d4-a3-dplb.sh](content/items/artifacts/002-p4d4-a3-dplb.sh)
- [003-gate.txt](content/items/artifacts/003-gate.txt)
- [004-score.txt](content/items/artifacts/004-score.txt)
- [005-steplog_summary.txt](content/items/artifacts/005-steplog_summary.txt)
- [006-samples_summary.txt](content/items/artifacts/006-samples_summary.txt)
- [007-summary.txt](content/items/artifacts/007-summary.txt)
- [008-score.txt](content/items/artifacts/008-score.txt)
- [009-health.txt](content/items/artifacts/009-health.txt)
- [010-steplog_summary.txt](content/items/artifacts/010-steplog_summary.txt)
- [011-samples_summary.txt](content/items/artifacts/011-samples_summary.txt)
- [012-dp_imbalance.py](content/items/artifacts/012-dp_imbalance.py)
