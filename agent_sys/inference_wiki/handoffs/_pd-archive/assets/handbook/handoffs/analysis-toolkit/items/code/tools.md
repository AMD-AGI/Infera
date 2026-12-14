# items/code - the analysis tools (desensitized copies)

What: stdlib-only Python 3 scripts used on every GLM-5.2 PD AgentX run 2026-10-19 .. 2026-10-28. Why: one comparable
row per run, per-rank queue distributions, time series of queues and workload, an independent re-scorer and an
effective-args differ - without a profiler. How: `python3 -I <tool> ...` on a run directory (see README "Sub-items"
T1-T7 and `items/command`).

Desensitization: workspace paths, user-name log prefixes (`<user>-llr-decode.log` -> `decode.log`,
`<user>-llr-prefill0.log` -> `prefill0.log`), colleague names and task names were replaced; llsum now finds hist.py
next to itself instead of a shared-filesystem path. The logic is unchanged (copied 2026-10-28 from the pack-ups /
the campaign workspace). `extract_pd_stats.py` is the SGLang binding script of the PD bottleneck-finder skill,
unchanged except one header line.

| file | origin | first used |
|---|---|---|
| llsum.py, hist.py | campaign workspace / g3g4 pack-up | 2026-10-23 / 2026-10-19 |
| bneck.py, qseries.py, argdiff.py | campaign workspace | 2026-10-24 |
| jsonl_score.py | campaign workspace | 2026-10-25 |
| isl_series.py | campaign workspace | 2026-10-26 |
| decode_stats_dcp.py, step_quantiles.py, agentx_context_load.py | dcp4-pd pack-up tools | 2026-10-22 |
| extract_pd_stats.py | PD bottleneck-finder skill (SGLang) | method reference |

Assumptions to change for a new deployment: log file names (bneck, qseries), 4 decode DP ranks (qseries), prefill
rank tag `PP0` (bneck, qseries), status-line regexes (all log parsers), aiperf JSON / export keys (llsum,
jsonl_score, isl_series, agentx_context_load), docker `-t` timestamps (step_quantiles), endpoint port fallback for the
role (hist.py, port 29101 = prefill in that harness).
