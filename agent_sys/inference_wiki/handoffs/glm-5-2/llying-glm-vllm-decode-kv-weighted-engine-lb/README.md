# GLM-5.2 vLLM decode KV weighted engine lb

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `bottleneck:load-balance` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `model:glm-5-2` `moe:routed` `parallelism:dp` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Retain the completed original experiment and corresponding control for the stated observation.

## Run and environment

GLM-5.2 vLLM v0.34 P4D4 DP4 D, MI355X, C104 3600s Nov 23. Actual context-aware overlay enabled in engine rank selector; retained in later qualified configs.

Original run identities: `a3`, `a4-gate`, `a5`.

## Results

a3→a5 actual KV distribution and residence improvement: context fitted imbalance0.83→0.43ms, rank KV>95% sample share53%→47%, D waiting p50/p90 4/11→3/10, preemptions20→10, TTFT p90 9.27→7.92s. Request-count imbalance worsened1.02→1.45ms, total step model1.86→1.87 and FULL median47ms unchanged. Full score 52,144→52,784 +1.2% within noise. These are observed results of the tested W14 + GEMM-table bundle, not an independent W14 effect estimate.

Comparison: Same-node a3 request-count engine LB versus a5 engine KV-aware W14 plus gated a4 BF16 table. W14 active log confirms, scripts/test_dplb_kv.py passes. Source explicitly no isolated table vs W14 full comparison, so publish exact two-change deployment only and interpret component directions.

Validation: a2 previous actual gate, a4 GEMM-table gate smoke6/6 GSM8K195/200 needle32/32 long31/32 AL3.461. Overlay routing unit tests pass in image; no separate numeric gate for routing-only a5. a5 complete12,701/5 dropped on 3600s. Later a7 same underlying W14+table stack native gate197/200 and real AL3.477. Failed a4 full score excluded.

## Reproduction

Use the producing Task with the pinned engine, model and workload indicated by this record. Inspect the retained launch/configuration, measurement assets and corresponding source manifest. Resolve each `WIKI_PATH_*` placeholder and anonymized endpoint for the authorized deployment. Repeat the stated comparison and its applicable correctness checks.

## Limitations

Original measured operation and its necessary controls within the stated validation boundary.


## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [002-p4d4-a5-dplbkv.sh](content/items/artifacts/002-p4d4-a5-dplbkv.sh)
- [003-a5-extra.env](content/items/artifacts/003-a5-extra.env)
- [004-make_dplb_kv_overlay.py](content/items/artifacts/004-make_dplb_kv_overlay.py)
- [005-test_dplb_kv.py](content/items/artifacts/005-test_dplb_kv.py)
- [006-glm52_decode_bf16_tuned_gemm.csv](content/items/artifacts/006-glm52_decode_bf16_tuned_gemm.csv)
- [007-score.txt](content/items/artifacts/007-score.txt)
- [008-steplog_summary.txt](content/items/artifacts/008-steplog_summary.txt)
- [009-gate.txt](content/items/artifacts/009-gate.txt)
- [010-lb-kv-active.txt](content/items/artifacts/010-lb-kv-active.txt)
- [011-score.txt](content/items/artifacts/011-score.txt)
- [012-health.txt](content/items/artifacts/012-health.txt)
- [013-samples_summary.txt](content/items/artifacts/013-samples_summary.txt)
- [014-steplog_summary.txt](content/items/artifacts/014-steplog_summary.txt)
- [015-summary.txt](content/items/artifacts/015-summary.txt)
- [016-gate.txt](content/items/artifacts/016-gate.txt)
