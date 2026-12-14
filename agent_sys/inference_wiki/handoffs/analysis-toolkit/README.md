# Per-run analysis toolkit (llsum, bneck, qseries, isl_series, jsonl_score, argdiff, extract_pd_stats)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:analysis`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/analysis-toolkit/README.md)

## Purpose

Applies to: any PD-disaggregated SGLang deployment benchmarked with an aiperf-based closed-loop client (AgentX / InferenceX style). The log parsers depend on SGLang's scheduler status-line format and rank prefixes; the aiperf-side tools depend on aiperf's export schema. The pattern (one comparable row per run + per-rank queue distributions + time series of queues and of the workload) is model- and engine-agnostic.

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/analysis-toolkit/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/analysis-toolkit/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/analysis-toolkit/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/analysis-toolkit/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/analysis-toolkit/README.md)
