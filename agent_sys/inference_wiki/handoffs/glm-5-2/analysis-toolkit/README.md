# Per-run analysis toolkit (llsum, bneck, qseries, isl_series, jsonl_score, argdiff, extract_pd_stats)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/analysis-toolkit/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What this node is: the small, log-only scripts that turned every GLM-5.2 PD AgentX run into comparable numbers, without a profiler and without touching the live stack. They read only what a run already writes: the AgentX (aiperf) result JSON, the aiperf per-request export `profile_export.jsonl`, the aiperf `server_metrics_export.csv` (SGLang Prometheus histograms scraped during the profiling window) and the SGLang scheduler status lines (`Prefill batch, ...` / `Decode batch, ...`) in the prefill and decode server logs.

| tool (items/code) | input | output | question it answers | |---|---|---|---| | `llsum.py` (+ `hist.py`) | result JSON + `server_metrics_export.csv` | ONE row per run: score, qps, ISL mean, TTFT p50/p90, TPOT, GPU/CPU cache hit, errors, KV-transfer latency, transfer stage, prefill queue time, decode transferred stage (p50/p90) | did the run get faster, and did the mix / the stage times move with it? | | `bneck.py` | decode + PP0 prefill server logs | steady-window per-DP-rank decode stats (running, KV usage, prealloc / transfer / queue, gen tok/s, implied step ms) and prefill PP0 stats (batches/s, new / cached tok/s, hit, queue / bootstrap / inflight / pending tokens) | which PD stage binds (queue grows upstream of the bottleneck)? | | `qseries.py` | same logs + a time window | the same counters per time bucket (decode summed over the DP ranks on a 10 s grid; rank min-max running) | does the binding stage drift inside the run? | | `isl_series.py` | `profile_export.jsonl` | per bucket of request start: count, ISL mean / p90, OSL mean, sum of ISL | does the workload itself drift inside the run? | | `jsonl_score.py` | `profile_export.jsonl` | the AgentX score recomputed from per-request records, plus TTFT p50/p90, ISL mean | what was the score when the result JSON was lost? | | `argdiff.py` | two server logs | keys whose effective `server_args` differ | what really differs between my run and the reference kit (defaults included)? | | `extract_pd_stats.py` | prefill + decode logs | steady-state mean / median / p95 / max of the five PD queue states, Mooncake throughput sum, transfer error scan | the queue-state verdict of the PD bottleneck-finder method | | `decode_stats_dcp.py`, `step_quantiles.py`, `agentx_context_load.py` | decode logs / aiperf export | ms/step + running + graph% for DPA or DCP decode; step p50/p90 binned by running; time-weighted decode rows and context | decode-step attribution under DCP / matched load; how much context the decode reads |

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/analysis-toolkit/items/env/environment.md)

## Results

- **jsonl_score on llr21 (result JSON lost to disk quota)** — 42983 (reference: llr14 43,043).
- **decode_stats_dcp validation (e2gA1)** — 47.6 (reference: 22k kit decode_stats parser).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/analysis-toolkit/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/analysis-toolkit/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/analysis-toolkit/README.md)
