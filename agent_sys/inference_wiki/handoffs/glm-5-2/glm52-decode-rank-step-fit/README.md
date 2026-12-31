# GLM-5.2 SGLang decode step-cost fit to rank request and context load

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:load-balance` `engine:sglang` `evidence:historical` `goal:max-tput` `goal:reduce-tpot` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `method:dpa` `model:glm-5-2` `moe:routed` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/trace-analysis/README.md).

## Purpose

Fit decode step cost to rank-level request and context pressure.

## Run and environment

October 21/23 historical GLM-5.2 SGLang TP8/DPA C176 diagnostic and same pair 1P1D C88 1800-second weight study, MI355X. Exported reports, equal-busiest-rank fit and per-request timing summaries. The AgentX timing used simulated acceptance 3.61.

Original run identities: `a5-pmtp C176 step fit`, `a4-spf2 C176 fit`, `ka9-pmtp-w0`, `ka9-pmtp-w1m`.

## Results

Original 2P1D C176 a5/a4-spf2 step-fit regressions yielded R² 0.934/0.941 with busiest-rank request and context predictors. In same-deployment C88 W=0 versus W=1M, busiest-rank median/p90 running 8/11→6/8, step median 44.4→41.2 ms, client ITL p90 18.0→12.6 ms, while mean TTFT 8.29→9.50 s. The route-weight estimate changed from ~180k to ~1M on a different stack, showing need re-fit. This is diagnostic example of distinct KV vs step-load imbalance; no standalone serving rating for the short timing-only arms.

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
- [015-RESULT.md](content/items/artifacts/015-RESULT.md)

## Reproduction

Fit the two C176 deployments separately. For the C88 weight comparison, match busiest-rank batches and compare step time, ITL and TTFT together.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-decode_step_fit.py](content/items/artifacts/001-decode_step_fit.py)
- [002-records_summary.py](content/items/artifacts/002-records_summary.py)
- [014-ctx_fit.py](content/items/artifacts/014-ctx_fit.py)

## Limitations

The weight was calibrated on a different stack. Lower ITL coincided with higher mean TTFT in the shorter timing window.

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
- [015-RESULT.md](content/items/artifacts/015-RESULT.md)
- [016-README.md](content/items/artifacts/016-README.md)
- [017-README.md](content/items/artifacts/017-README.md)
- [018-ITL-AND-NEXT-STEPS.md](content/items/artifacts/018-ITL-AND-NEXT-STEPS.md)
