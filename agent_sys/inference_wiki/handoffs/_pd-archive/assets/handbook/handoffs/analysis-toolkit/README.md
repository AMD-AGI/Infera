# Per-run analysis toolkit (llsum, bneck, qseries, isl_series, jsonl_score, argdiff, extract_pd_stats)

Completed diagnostic/reproduction procedure and selected observed outputs.

What this node is: the small, log-only scripts that turned every GLM-5.2 PD AgentX run into comparable numbers, without a profiler and without touching the live stack. They read only what a run already writes: the AgentX (aiperf) result JSON, the aiperf per-request export `profile_export.jsonl`, the aiperf `server_metrics_export.csv` (SGLang Prometheus histograms scraped during the profiling window) and the SGLang scheduler status lines (`Prefill batch, ...` / `Decode batch, ...`) in the prefill and decode server logs.

| tool (items/code) | input | output | question it answers |
|---|---|---|---|
| `llsum.py` (+ `hist.py`) | result JSON + `server_metrics_export.csv` | ONE row per run: score, qps, ISL mean, TTFT p50/p90, TPOT, GPU/CPU cache hit, errors, KV-transfer latency, transfer stage, prefill queue time, decode transferred stage (p50/p90) | did the run get faster, and did the mix / the stage times move with it? |
| `bneck.py` | decode + PP0 prefill server logs | steady-window per-DP-rank decode stats (running, KV usage, prealloc / transfer / queue, gen tok/s, implied step ms) and prefill PP0 stats (batches/s, new / cached tok/s, hit, queue / bootstrap / inflight / pending tokens) | which PD stage binds (queue grows upstream of the bottleneck)? |
| `qseries.py` | same logs + a time window | the same counters per time bucket (decode summed over the DP ranks on a 10 s grid; rank min-max running) | does the binding stage drift inside the run? |
| `isl_series.py` | `profile_export.jsonl` | per bucket of request start: count, ISL mean / p90, OSL mean, sum of ISL | does the workload itself drift inside the run? |
| `jsonl_score.py` | `profile_export.jsonl` | the AgentX score recomputed from per-request records, plus TTFT p50/p90, ISL mean | what was the score when the result JSON was lost? |
| `argdiff.py` | two server logs | keys whose effective `server_args` differ | what really differs between my run and the reference kit (defaults included)? |
| `extract_pd_stats.py` | prefill + decode logs | steady-state mean / median / p95 / max of the five PD queue states, Mooncake throughput sum, transfer error scan | the queue-state verdict of the PD bottleneck-finder method |
| `decode_stats_dcp.py`, `step_quantiles.py`, `agentx_context_load.py` | decode logs / aiperf export | ms/step + running + graph% for DPA or DCP decode; step p50/p90 binned by running; time-weighted decode rows and context | decode-step attribution under DCP / matched load; how much context the decode reads |

## Source and conditions

Original recorded handoff: `analysis-toolkit`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| jsonl_score validation |  | official scores llr14 43,043 / llr19 42,659 |
| jsonl_score on llr21 (result JSON lost to disk quota) | 42983 | llr14 43,043 |
| NUL-line-dropped reprocessing (no re-scorer yet) |  | official scores |
| decode_stats_dcp validation (e2gA1) | 47.6 | 22k kit decode_stats parser |
| trace_step_breakdown validation | 23.57 | GPU-annotation cross-check 23.58 ms/step |
| llr24 C96 bneck/qseries/isl_series | 44432 | C80/C88 of same config |
| argdiff ppda3 vs teammate llr7 |  | teammate kit |
| PD queue readout under DCP4 decode (C40 -> C52) |  | C40 run of the same config |

## Procedure

The tools are cheap (stdlib, read-only, seconds per run); they are a minimum bar for making runs comparable, not a
checklist to polish. Run the ones that answer the question at hand; skip the rest.

Step 0 - before a costly run (a new lever, a new shape, a kernel swap): read what the last runs already logged.
Run `llsum` + `bneck` (+ `qseries` / `isl_series`) on the current best run and name the binding stage and the
hypotheses the next experiment should discriminate between; see "Open directions" for the code paths and
upstream threads to read first. If the readout already rules a hypothesis out (e.g. a lever on a stage that is
not binding), the GPU run is not needed.

Inputs worth keeping per run (set them up in the harness before the first run):
- the aiperf result `agentx_conc<C>.json`, `profile_export.jsonl` and `server_metrics_export.csv`
  (`server_metrics_export.csv` exists only if the client scrapes the servers' `/metrics`);
- the prefill and decode server logs with the scheduler status lines. Knob: SGLang `--decode-log-interval`
  (the tools assume 40, the SGLang default; `decode_stats_dcp.py` / `step_quantiles.py` take `--interval`);
- optional (branch diagnostic, not upstream): `SGLANG_LOG_DECODE_SEQ_LENS=1` adds rows / sum / max context to each
  decode line (used on the DCP decode runs).

Typical procedure per run (`items/command` has the calls with placeholders; order and selection are guidance):
1. `llsum.py ${RUN_DIR}` -> append the row to the campaign summary table (header line printed first).
2. `bneck.py ${RUN_DIR} 10 3` -> steady window = first decode line with `#running-req >= 8`, plus 10 min, to the
   last such line minus 3 min. Read per decode rank: running mean/p50/p90, KV token usage, `#prealloc-req`
   mean and fraction of lines > 0, `#transfer-req`, `#queue-req`, implied step ms; prefill PP0: batches/s,
   `#bootstrap-req`, `#inflight-req`, `#queue-req`, `#pending-token`.
3. `qseries.py ${RUN_DIR} <profiling start HH:MM:SS> <start + 60 min> 10` and
   `isl_series.py profile_export.jsonl 10` -> look for drift (running falling while KV usage stays high; ISL rising).
4. If the result JSON is missing or corrupt: `jsonl_score.py profile_export.jsonl <n_gpus>`; trust it only after it
   reproduced the official score of an intact run on the same harness.
5. When reproducing a reference recipe: `argdiff.py <our server log> <reference server log> ours ref`, both legs.
6. For a formal five-state verdict: `extract_pd_stats.py --prefill ... --decode ... --rank <tag> --run-min <n>`
   once per configuration, and compare configurations.
7. Pack the outputs with the run (gather step, T8), not the multi-GB logs.

Decision rule (how the outputs were used): a run is kept or rejected on the summary row read as a whole - score AND
qps AND ISL mean AND TTFT/TPOT AND hit rates AND stage percentiles - against a named reference and the noise band
(see `judge-beyond-score`); the binding stage is read from bneck / qseries before choosing the next lever (see
`bottleneck-localization`). The tools themselves never decide; they make every run comparable term by term.

## Applicability

The tools are stdlib-only, read-only Python 3 parsers of run outputs and need no GPU. They were validated on GLM-5.2-MXFP4 PD runs on MI355X (SGLang v0.5.21- and v0.5.22-based ROCm images, Mooncake RDMA KV transfer; PP4 x TP1 and DPA prefill, TP4/DPA4 and DCP4 decode) driven by the InferenceX AgentX client on aiperf with a 3600 s window. They assume that engine's `Prefill batch,` / `Decode batch,` status lines at `--decode-log-interval 40` and that client's export schemas, and the accept lengths in those logs were simulated. Re-validate each parser before using it on another engine version, client or shape.

## Watch out

1. Validate each parser against a run with a known answer before trusting it, and re-validate after an engine or client upgrade. Log formats and export schemas change, and a parser that misses lines fails silently.
2. Do not compare step times across definitions: `bneck.py` implies the step from running x accept / gen tok/s on busy lines, `decode_stats_dcp.py` divides the wall window by the steps (idle gaps included) and `step_quantiles.py` uses the status-line gap / interval. Under simulated acceptance the implied step uses the forced accept length.
3. Windows and filters change means. `bneck.py` skips 10 min after the first busy line and drops the last 3 min, and the `extract_pd_stats.py --run-min` default of 15 is per rank, so on a DPA4 decode whose per-rank running averages below 15 it drops most steady lines (inferred from the code); set it to about half the per-rank running.
4. Rank tags depend on the shape: DPA ranks log `DP<r> TP<t>`, a PP prefill `PP<s>` (count PP0 only, because every stage repeats the batch) and a DCP decode `TP<t> EP<t>`. `extract_pd_stats.py` applies one `--rank` filter to both legs, and `qseries.py` hard-codes 4 decode DP ranks.
5. `hist.py` p50/p90 are means of per-rank estimates, not pooled quantiles; use them for run-to-run comparison only. A re-scored run is like-for-like only after `jsonl_score.py` reproduced the official score of an intact run on the same harness; reprocessing with NUL lines dropped was not.
6. Read qps, mean ISL and the time series next to the score. A higher score at equal qps can be a longer request mix, and the AgentX ISL mean drifted upward within a 3600 s run.
7. Parse only real `Prefill batch,` / `Decode batch,` status lines, because a naive grep also matches the `server_args` echo. `argdiff.py` compares `server_args` only; diff the container environment (`MC_*`, `HSA_*`) separately.
8. These log statistics localize a stage; they do not establish a mechanism.
