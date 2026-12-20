# GLM-5.2 decode rank step fit

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:load-balance` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `method:dpa` `model:glm-5-2` `moe:routed` `precision:mxfp4` `role:diagnostic` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/trace-analysis/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

October 21/23 historical GLM-5.2 SGLang TP8/DPA C176 diagnostic and same pair 1P1D C88 1800-second weight study, MI355X. Exported reports, equal-busiest-rank fit and per-request timing summaries.

Original run identities: `a5-pmtp C176 step fit`, `a4-spf2 C176 fit`, `ka9-pmtp-w0`, `ka9-pmtp-w1m`.

## Results

Original 2P1D C176 a5/a4-spf2 step-fit regressions yielded R² 0.934/0.941 with busiest-rank request and context predictors. In same-deployment C88 W=0 versus W=1M, busiest-rank median/p90 running 8/11→6/8, step median44.4→41.2 ms, client ITL p90 18.0→12.6 ms, while mean TTFT 8.29→9.50 s. The route-weight estimate changed from ~180k to ~1M on a different stack, showing need re-fit. This is diagnostic example of distinct KV vs step-load imbalance; no standalone serving rating for the short timing-only arms.

Comparison: Fit step time at fixed window using per-rank running request and token count; compare by active load, then same-environment router weight arms. Source quotes candidate versus baseline at same deployment but only short window, TTFT tradeoff.

Validation: Raw processed decode_fit.txt, records_summary.txt, benchmark metrics, flush checks, and source fit implementation retained. Reproducible diagnostic statistics demonstrate why mean balance and busiest rank differ; actual output-quality qualification for an isolated weight change unavailable, so no performance admission.

### Retained output and validation examples

- [002-records_summary.py](content/items/artifacts/002-records_summary.py)
- [003-decode_fit.txt](content/items/artifacts/003-decode_fit.txt)
- [004-records_summary.txt](content/items/artifacts/004-records_summary.txt)
- [005-decode_fit.txt](content/items/artifacts/005-decode_fit.txt)
- [006-decode_fit.txt](content/items/artifacts/006-decode_fit.txt)
- [007-records_summary.txt](content/items/artifacts/007-records_summary.txt)
- [008-records_summary.txt](content/items/artifacts/008-records_summary.txt)
- [009-profile_export_aiperf.json](content/items/artifacts/009-profile_export_aiperf.json)
- [010-profile_export_aiperf.json](content/items/artifacts/010-profile_export_aiperf.json)
- [011-flush_check.txt](content/items/artifacts/011-flush_check.txt)
- [012-flush_check.txt](content/items/artifacts/012-flush_check.txt)
- [015-RESULT.zh-CN.md](content/items/artifacts/015-RESULT.zh-CN.md)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-decode_step_fit.py](content/items/artifacts/001-decode_step_fit.py)
- [002-records_summary.py](content/items/artifacts/002-records_summary.py)
- [014-ctx_fit.py](content/items/artifacts/014-ctx_fit.py)

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-decode_step_fit.py](content/items/artifacts/001-decode_step_fit.py)
- [002-records_summary.py](content/items/artifacts/002-records_summary.py)
- [003-decode_fit.txt](content/items/artifacts/003-decode_fit.txt)
- [004-records_summary.txt](content/items/artifacts/004-records_summary.txt)
- [005-decode_fit.txt](content/items/artifacts/005-decode_fit.txt)
- [006-decode_fit.txt](content/items/artifacts/006-decode_fit.txt)
- [007-records_summary.txt](content/items/artifacts/007-records_summary.txt)
- [008-records_summary.txt](content/items/artifacts/008-records_summary.txt)
- [009-profile_export_aiperf.json](content/items/artifacts/009-profile_export_aiperf.json)
- [010-profile_export_aiperf.json](content/items/artifacts/010-profile_export_aiperf.json)
- [011-flush_check.txt](content/items/artifacts/011-flush_check.txt)
- [012-flush_check.txt](content/items/artifacts/012-flush_check.txt)
- [013-BATCH-DIST.md](content/items/artifacts/013-BATCH-DIST.md)
- [014-ctx_fit.py](content/items/artifacts/014-ctx_fit.py)
- [015-RESULT.zh-CN.md](content/items/artifacts/015-RESULT.zh-CN.md)
- [016-README.zh-CN.md](content/items/artifacts/016-README.zh-CN.md)
- [017-README.zh-CN.md](content/items/artifacts/017-README.zh-CN.md)
- [018-ITL-AND-NEXT-STEPS.zh-CN.md](content/items/artifacts/018-ITL-AND-NEXT-STEPS.zh-CN.md)
