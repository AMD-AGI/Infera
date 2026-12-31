# GLM-5.2 SGLang PD stage residence closure at C80 and C112

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:capacity` `bottleneck:load-balance` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `method:littles-law` `method:queue-analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:p`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/queue-residence/README.md).

## Purpose

Check whether prefill waiting overlaps reserved decode KV.

## Run and environment

September 22 GLM-5.2 SGLang P8D8/DP8 MI355X, closed-loop AgentX C80/C112, 3600-second profiling windows. This diagnostic observation bundle measures queue stages and workload composition in the original benchmark contract; C112 is a diagnostic operating point, not a promoted optimization. The AgentX timing used simulated acceptance 3.61.

Original run identities: `main-20260922 C80 profiling`, `main-20260922 C112 profiling`.

## Results

Paired P/D timing at C80 9,651 vs C112 9,321 requests. C80 mean P queue 5.5757s, D allocation wait 0.0341s; C112 22.4091s and 0.7932s. Independently rechecked cohort residence using 3600-second durations: P queue 14.948→58.021 vs summed gauges 14.966→58.433, D generation 35.206→32.399 vs gauges 35.420→32.616. D transfer-wait cohort demand 25.255→72.571. Miss≥32K subset 3.44%→4.83% requests carried 41.58%→57.03% of misses. Source input-token×stage-residence proxy 8.506M→13.288M vs actual D KV 8.636M→13.473M; overlap of P queue and D reserved KV explains capacity pressure.

Comparison: Within each concurrency align client request IDs and P/D trace events, joined cohort stage demand versus independent sampled gauges. Compare same-size strata and separate heavy misses and KV residence stages; distinguish transfer waiting (includes upstream) from wire time.

Validation: Original summary.json provides stage counts/means, full join coverage (9651/9662 and 9321/9354 sent), per-rank totals, cache data and request processing. Runtime-summary.json provides phase windows, per-rank gauge samples and missing/error coverage. Smoke-validation.json confirms 8 traced P/D pairs. Arithmetic replay from retained actual outputs validates closure; raw complete trace data stays in original external source, not claimed available.

### Retained output and validation examples

- [001-summary.json.gz](content/items/artifacts/001-summary.json.gz)
- [003-span-summary.json](content/items/artifacts/003-span-summary.json)
- [004-balance-summary.json](content/items/artifacts/004-balance-summary.json)
- [007-smoke-validation.json](content/items/artifacts/007-smoke-validation.json)
- [017-ANALYSIS.md](content/items/artifacts/017-ANALYSIS.md)

## Reproduction

Use `gzip -dc` to inspect compressed payloads. Line numbers refer to the decompressed text.

Replay the C80 and C112 stage joins below. Compare cohort residence times crossing rate with summed gauges and inspect the large-miss share at each load.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [006-effective-config.json](content/items/artifacts/006-effective-config.json)
- [008-analyze.py](content/items/artifacts/008-analyze.py)
- [009-analyze_runtime.py](content/items/artifacts/009-analyze_runtime.py)
- [010-analyze_spans.py](content/items/artifacts/010-analyze_spans.py)
- [011-analyze_root_cause.py](content/items/artifacts/011-analyze_root_cause.py)
- [012-analyze_chunk_evidence.py](content/items/artifacts/012-analyze_chunk_evidence.py)
- [013-analyze_joint_cache.py](content/items/artifacts/013-analyze_joint_cache.py)

### Joined-population replay


Run `python3 -I ../../../utils/replay_diagnostics.py joined-residence content/replay/joined-residence.json` from this Handoff directory. The input declares each role's eight DP ranks from the effective configuration, and the replay rejects a gauge that lacks any of them. The actual C80/C112 paired-request counts and independent rank means reproduce occupancy closure for P queue and D generation: summed rank means exceed the cohort demand by 0.12% to 0.70% of the sampled occupancy (`relative_residual`). Source-reported token-seconds approximations remain explicitly scoped.

## Limitations

The KV proxy uses input tokens times residence. It approximates memory demand and does not replace actual allocator counters.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-summary.json.gz](content/items/artifacts/001-summary.json.gz)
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
- [014-README.md](content/items/artifacts/014-README.md)
- [015-BOTTLENECK-PP8-20261109.md](content/items/artifacts/015-BOTTLENECK-PP8-20261109.md)
- [016-BATCH-DIST.md](content/items/artifacts/016-BATCH-DIST.md)
- [017-ANALYSIS.md](content/items/artifacts/017-ANALYSIS.md)
- [018-first_run_partial_rca.md](content/items/artifacts/018-first_run_partial_rca.md)
- [019-full_run_rca.md](content/items/artifacts/019-full_run_rca.md)
- [020-RECOVERY-AND-FINDINGS.md](content/items/artifacts/020-RECOVERY-AND-FINDINGS.md)
- [Joined request and rank-population input](content/replay/joined-residence.json)
- [Actual CPU replay observations](content/replay/observations.json)
