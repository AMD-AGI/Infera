# GLM-5.2 pd residence c80 c112 closure

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:capacity` `bottleneck:load-balance` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:glm-5-2` `moe:routed` `precision:mxfp4` `role:diagnostic` `scope:di` `stage:d` `stage:kv` `stage:p`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/queue-residence/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

September 22 GLM-5.2 SGLang P8D8/DP8 MI355X, closed-loop AgentX C80/C112, 3600-second profiling windows. This diagnostic observation bundle measures queue stages and workload composition in the original benchmark contract; C112 is a diagnostic operating point, not a promoted optimization.

Original run identities: `main-20260922 C80 profiling`, `main-20260922 C112 profiling`.

## Results

Paired P/D timing at C80 9,651 vs C112 9,321 requests. C80 mean P queue 5.5757s, D allocation wait 0.0341s; C112 22.4091s and 0.7932s. Independently rechecked cohort residence using 3600-second durations: P queue 14.948→58.021 vs summed gauges 14.966→58.433, D generation 35.206→32.399 vs gauges35.420→32.616. D transfer-wait cohort demand 25.255→72.571. Miss≥32K subset 3.44%→4.83% requests carried 41.58%→57.03% of misses. Source input-token×stage-residence proxy 8.506M→13.288M vs actual D KV 8.636M→13.473M; overlap of P queue and D reserved KV explains capacity pressure.

Comparison: Within each concurrency align client request IDs and P/D trace events, joined cohort stage demand versus independent sampled gauges. Compare same-size strata and separate heavy misses and KV residence stages; distinguish transfer waiting (includes upstream) from wire time.

Validation: Original summary.json provides stage counts/means, full join coverage (9651/9662 and 9321/9354 sent), per-rank totals, cache data and request processing. Runtime-summary.json provides phase windows, per-rank gauge samples and missing/error coverage. Smoke-validation.json confirms 8 traced P/D pairs. Arithmetic replay from retained actual outputs validates closure; raw complete trace data stays in original external source, not claimed available.

### Retained output and validation examples

- [001-summary.json](content/items/artifacts/001-summary.json)
- [003-span-summary.json](content/items/artifacts/003-span-summary.json)
- [004-balance-summary.json](content/items/artifacts/004-balance-summary.json)
- [007-smoke-validation.json](content/items/artifacts/007-smoke-validation.json)
- [017-ANALYSIS.zh-CN.md](content/items/artifacts/017-ANALYSIS.zh-CN.md)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [006-effective-config.json](content/items/artifacts/006-effective-config.json)
- [008-analyze.py](content/items/artifacts/008-analyze.py)
- [009-analyze_runtime.py](content/items/artifacts/009-analyze_runtime.py)
- [010-analyze_spans.py](content/items/artifacts/010-analyze_spans.py)
- [011-analyze_root_cause.py](content/items/artifacts/011-analyze_root_cause.py)
- [012-analyze_chunk_evidence.py](content/items/artifacts/012-analyze_chunk_evidence.py)
- [013-analyze_joint_cache.py](content/items/artifacts/013-analyze_joint_cache.py)

### Joined-population replay


Run `python3 -I ../../../utils/replay_diagnostics.py joined-residence content/replay/joined-residence.json` from this Handoff directory. The actual C80/C112 paired-request counts and independent rank means reproduce occupancy closure for P queue and D generation. Source-reported token-seconds approximations remain explicitly scoped.

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-summary.json](content/items/artifacts/001-summary.json)
- [003-span-summary.json](content/items/artifacts/003-span-summary.json)
- [004-balance-summary.json](content/items/artifacts/004-balance-summary.json)
- [005-chunk-evidence.json](content/items/artifacts/005-chunk-evidence.json)
- [006-effective-config.json](content/items/artifacts/006-effective-config.json)
- [007-smoke-validation.json](content/items/artifacts/007-smoke-validation.json)
- [008-analyze.py](content/items/artifacts/008-analyze.py)
- [009-analyze_runtime.py](content/items/artifacts/009-analyze_runtime.py)
- [010-analyze_spans.py](content/items/artifacts/010-analyze_spans.py)
- [011-analyze_root_cause.py](content/items/artifacts/011-analyze_root_cause.py)
- [012-analyze_chunk_evidence.py](content/items/artifacts/012-analyze_chunk_evidence.py)
- [013-analyze_joint_cache.py](content/items/artifacts/013-analyze_joint_cache.py)
- [014-README.zh-CN.md](content/items/artifacts/014-README.zh-CN.md)
- [015-BOTTLENECK-PP8-20261109.zh-CN.md](content/items/artifacts/015-BOTTLENECK-PP8-20261109.zh-CN.md)
- [016-BATCH-DIST.md](content/items/artifacts/016-BATCH-DIST.md)
- [017-ANALYSIS.zh-CN.md](content/items/artifacts/017-ANALYSIS.zh-CN.md)
- [018-first_run_partial_rca.zh-CN.md](content/items/artifacts/018-first_run_partial_rca.zh-CN.md)
- [019-full_run_rca.zh-CN.md](content/items/artifacts/019-full_run_rca.zh-CN.md)
- [020-RECOVERY-AND-FINDINGS.zh-CN.md](content/items/artifacts/020-RECOVERY-AND-FINDINGS.zh-CN.md)
- [Joined request and rank-population input](content/replay/joined-residence.json)
- [Actual CPU replay observations](content/replay/observations.json)
