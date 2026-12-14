# Per-run analysis toolkit (llsum, bneck, qseries, isl_series, jsonl_score, argdiff, extract_pd_stats)

## Purpose

What this node is: the small, log-only scripts that turned every GLM-5.2 PD AgentX run into comparable numbers,
without a profiler and without touching the live stack. They read only what a run already writes: the AgentX
(aiperf) result JSON, the aiperf per-request export `profile_export.jsonl`, the aiperf `server_metrics_export.csv`
(SGLang Prometheus histograms scraped during the profiling window) and the SGLang scheduler status lines
(`Prefill batch, ...` / `Decode batch, ...`) in the prefill and decode server logs.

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

Applies to: any PD-disaggregated SGLang deployment benchmarked with an aiperf-based closed-loop client (AgentX /
InferenceX style). The log parsers depend on SGLang's scheduler status-line format and rank prefixes; the
aiperf-side tools depend on aiperf's export schema. The pattern (one comparable row per run + per-rank queue
distributions + time series of queues and of the workload) is model- and engine-agnostic.

Transferability: [agnostic] (method and output layout); the regexes are SGLang / aiperf specific and must be checked
against a new engine version's log lines.

Takeaway for a new model: before the first tuning run, have (1) a one-row summary that puts throughput next to qps,
ISL, both latency axes, cache hits and the per-stage histogram percentiles, (2) a steady-window per-rank queue
readout of both legs, (3) 10-min series of the queues and of ISL, (4) an independent re-scorer validated against a
run that has the official result, and (5) a `server_args` differ. Validate each parser once against a run with a
known answer, then run them routinely and keep their outputs in the run's pack-up instead of raw logs.

## Tree position

- Parent handoff: `tools` - Tools (log-only analysis, probes, run automation, kernel and transfer instrumentation).
- Ancestors: `tools` -> `root` (PD-disaggregated AgentX throughput tuning knowledge tree).
- Child handoffs: none (leaf).
- Inline sub-nodes: none assigned in the tree; covered here as subsections T1-T9 under "Sub-items" (one per tool,
  plus the pack-up gather step and the teammate's per-run report format).
- Cross-links (edges from the tree):
  - `serves -> bottleneck-localization` (bneck / qseries / extract_pd_stats produce the queue-state readout the
    five-state verdict rule uses)
  - `serves -> judge-beyond-score` (llsum / summary rows put qps, ISL, TTFT/TPOT, hits and stage percentiles next to
    the score; isl_series shows mix drift)
- Related nodes (not formal edges): `node-probes` (1-s hardware/CPU probes and the 5-s /metrics sampler that
  complement these log-only tools), `matched-load-step-time` (busiest-rank step binning, see T6/T9),
  `metric-semantics` (what the counters these tools read actually mean), `noise-replicates`,
  `kernel-profiling-graphs` (trace_step_breakdown, mentioned in T6).

## How to run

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

## Result

These are tools, so there is no throughput delta of their own. The rows below are (a) validations - the tool
reproduced a known answer - and (b) the uses that changed a decision. n = 1 per row unless stated.

| # | tool / use | value | reference | date | status | evidence |
|---|---|---|---|---|---|---|
| 1 | jsonl_score validation | reproduced llr14 = 43,043 and llr19 = 42,659 exactly | official agentx_conc80.json scores of those runs | 2026-10-25 | validated | experiment |
| 2 | jsonl_score on llr21 (llr14 + prefill `SGLANG_PP_COMM_OVERLAP=1`, C80; result JSON not written because the shared filesystem hit its quota) | 10,186 records (2 bad lines), span 3630 s, score 42,983, ISL mean 121,537, TTFT p50/p90 3.17 / 6.81 s | llr14 43,043 (TTFT 3.47 / 9.04) | 2026-10-25 | used: llr21 kept as the new base (score within noise of llr14, TTFT p90 -25 %) | experiment |
| 3 | earlier disk-full event without a re-scorer: aiperf export had one NUL-filled line in each of two benches, the client's result processing failed | dropping the NUL line gave UNOFFICIAL 16,905 / 17,693 tok/s/GPU (ofg4h4 A1 / A2, an older v0.5.21 round) | not like-for-like (records lost; A2 was a continuation without the driver) | 2026-10-18 | info (why jsonl_score was written) | experiment |
| 4 | decode_stats_dcp validation (22k-kit run e2gA1) | lines 7653, ms/step 47.6, run 3.81, gen/DP 293.4, imb 1.427, pf_batches 5024 - all exactly as the kit's own parser | the 22k kit's decode_stats parser, same window | 2026-10-22 | validated | experiment |
| 5 | trace_step_breakdown validation (local SGLang ROCm trace) | 23.57 ms/step (CPU-span attribution) vs 23.58 (GPU-annotation cross-check) | GPU-side step annotations | 2026-10-22 | validated; GLM/DSA kernel-name regexes untested at writing | experiment |
| 6 | llsum + bneck + qseries + isl_series on llr24 (C96, the then-best 44,432 tok/s/chip) | see T2 table: decode per rank running mean 12.2-13.3, KV usage 0.90-0.91, prealloc > 0 on 57-61 % of lines, step p50 55.0-55.6 ms; prefill PP0 1.96 batch/s, bootstrap mean 7.21 | C80 / C88 rows of the same config | 2026-10-26 | used: verdict decode-bound (compute and KV capacity) at C96, with node probes (decode GPU use 100 %, VRAM 286-288 of 288 GiB) and the C80 -> C96 trend (+20 % concurrency gave +2.3 % req/s) | experiment (log statistics) |
| 7 | qseries + isl_series inside llr24 | decode running (4-rank sum) 35.3 -> 55.4 -> 65.7 -> 66.5 -> 47.0 -> 36.1 per 10 min while KV usage stayed 0.86-0.93 after the first 10 min; ISL mean 104,941 / 116,774 / 106,633 / 99,074 / 146,963 / 166,027 | whole-run means | 2026-10-26 | used: within-run drift found (running falls as ISL rises at near-constant KV usage; read as fewer, longer requests fitting the fixed KV pool - correlation, not a tested mechanism) | experiment (log statistics) |
| 8 | argdiff of our run ppda3 (PP4 prefill + DPA4 decode on our harness, with the router's decode-demand balancing on) vs the teammate kit run llr7 | decode `disaggregation_decode_extra_slots` 48 vs 0, `cuda_graph_max_bs_decode` 64 vs 256, `max_running_requests` 96 vs 256, mem fraction 0.95 vs 0.92; prefill HiCache 260 vs 250 GB | - | 2026-10-24 | used: listed the remaining ours-only differences, after a separate check (kit launch script, router startup line) showed that a router feature believed missing was already on in every kit run | experiment (log diff) |
| 9 | llsum rows at C104 (llr37r2 = replicate of the best stack, llr50 / llr51 / llr52 = one-variable runs on it) | 47,795 / 48,010 / 48,806 / 47,402; qps 3.188 / 3.209 / 3.208 / 3.163; ISL 118,974 / 118,718 / 120,796 / 118,969 | each other | 2026-10-28 | illustration: llr51 (+ decode mem 0.96) is +1.7 % on score vs llr50 at equal qps (3.208 vs 3.209) and +1.8 % ISL; vs the reference (C104 mean 48,204) it is +1.2 %; unreplicated | experiment |
| 10 | PD queue readout under DCP4 decode (bottleneck-finder method; the pack-up lists extract_pd_stats as its queue-readout tool, exact invocation not recorded) | C40 -> C52: decode running flat ~18.5-19.4; decode transfer-in 4.9 -> 18.2; prefill in-flight 1.8 -> 3.6 per rank | C40 run of the same config | 2026-10-22 | used: "transfer-bound pattern per the skill", NOT confirmed by transfer timing | experiment (log statistics) |

Noise band: the tools are deterministic on a given log; the run-to-run spread they expose on this campaign is
+-0.8-0.9 % around a 3-run mean at C80 (up to 1.6 % between two unchanged runs) and about +-1 % at C104 (3 runs)
(see `noise-replicates`). Replicates: rows 1 and 4 each validated on the
stated runs only (two runs for jsonl_score, one for decode_stats_dcp).

## Sub-items

### T1 - llsum (one row per run) and hist (stage histograms)
`llsum.py <run dir>` reads `agentx/agentx_conc*.json` and calls `hist.py` on the run's `server_metrics_export.csv`.
Columns: `round score qps isl ttft_p50 ttft_p90 tpot gpu_hit cpu_hit err kvlat xfer_stage pqueue dtransferred`.
- score = `request_metrics.throughput.per_gpu.total_tput_tps` (tok/s/GPU); qps = `request_metrics.qps.mean`;
  isl = `tokens.input.mean`; TPOT = `latency.tpot.mean` (ms); hits = `server_metrics.cache.{gpu,cpu}_cache_hit_rate`;
  err = `request_accounting.records_error_dropped`.
- stage columns (p50/p90, from hist): prefill `kv_transfer_latency_ms` (shown in s), prefill
  `per_stage_req_latency_seconds{stage=prefill_transfer_kv_cache}`, prefill `queue_time_seconds`, decode
  `per_stage_req_latency_seconds{stage=decode_transferred}`.
- hist aggregation (code read): count-weighted average over DP ranks; p50 / p90 = MEAN of the per-rank estimates
  (an approximation, labelled so in the script). Role = the CSV's `engine_type` column, else by endpoint port.
- The earlier harness variant (summary2, 2026-10-22/23) wrote the same row as TSV with p50 / p90 / avg and three
  more histograms: `kv_transfer_speed_gb_s`, `kv_transfer_total_mb`, and a bench / conc column per row. Example
  (C56; dcpx11 = DCP4 decode, g3x1 = DPA4 decode, same prefill side): `kv_transfer_total_mb` p50 23,292.86 vs
  4,529.31 (~5x) at a similar transfer-stage p50 (0.95 vs 1.06 s). What that histogram counts per sample under DCP
  (per rank or per request) was not checked here; see `metric-semantics`.

Example row (llr24, C96):
`llr24-c96 44432 2.942 119883 5.51 16.27 17.6 0.431 0.210 4 1.81/4.13 1.79/3.84 0.09/1.44 4.10/9.05`

### T2 - bneck (steady-window per-rank stats)
`bneck.py <run dir> [skip_min=10] [tail_min=3]` parses `Decode batch,` lines from `logs/decode.log` and
`Prefill batch,` lines from `logs/prefill0.log` (log names as in the teammate kit; adapt). Window: first decode line
with `#running-req >= 8` + skip, to the last such line - tail. Implied step ms per line = 1000 x running x
`accept len` / `gen throughput (token/s)` (lines with gen > 1). Prefill: only `PP0` lines (the kit's PP4 prefill;
every PP stage repeats the batch).

llr24 (C96, 45.5-min window):

| decode rank | lines | running mean/p50/p90 | KV usage mean/max | prealloc mean / frac>0 | transfer mean | queue mean | gen tok/s | step ms p50/p90 |
|---|---|---|---|---|---|---|---|---|
| DP0 | 1138 | 12.2 / 12 / 19 | 0.91 / 1.00 | 2.2 / 0.61 | 4.1 | 0.0 | 729 | 55.3 / 83.7 |
| DP1 | 1138 | 13.2 / 13 / 20 | 0.90 / 1.00 | 2.2 / 0.59 | 4.3 | 0.0 | 785 | 55.0 / 84.4 |
| DP2 | 1137 | 13.3 / 12 / 20 | 0.91 / 1.00 | 2.1 / 0.57 | 4.5 | 0.0 | 796 | 55.2 / 83.9 |
| DP3 | 1138 | 13.0 / 12 / 20 | 0.90 / 1.00 | 2.2 / 0.58 | 4.9 | 0.0 | 779 | 55.6 / 84.6 |

Prefill PP0: 5353 batches (1.96/s), new 14,380 tok/s, cached 351,719 tok/s, hit 0.961; `#queue-req` mean 2.69,
`#bootstrap-req` mean 7.21 (p90 21), `#inflight-req` mean 8.29, `#pending-token` mean 334,999.
Read with the C80 / C88 rows of the same config (pack-up table): prealloc-wait fraction 0.11 -> 0.35 -> 0.59 and
prefill bootstrap 0.8 -> 3.1 -> 7.2 as concurrency rose 80 -> 88 -> 96, with +2.3 % req/s for +20 % concurrency.

### T3 - qseries (queue time series)
`qseries.py <run dir> <start HH:MM:SS> <end HH:MM:SS> [bucket_min=5]` (10 was used). Decode: each rank's latest line
is carried forward on a 10 s grid, summed over ranks, averaged per bucket; also mean / max-rank KV usage and the
min-max of per-rank running (imbalance). Prefill PP0: line means of queue / bootstrap / inflight / pending tokens
and new / cached tok/s, batches/s. The script hard-codes 4 decode DP ranks.

llr24 (C96), 10-min buckets from the profiling start:

| bucket | decode running (sum) | prealloc | transfer | KV usage mean/max | rank running min-max | prefill bootstrap | prefill batches/s |
|---|---|---|---|---|---|---|---|
| 0 | 35.3 | 3.7 | 10.5 | 0.55 / 0.58 | 8.1-10.0 | 3.4 | 2.31 |
| 10 | 55.4 | 2.1 | 14.8 | 0.86 / 0.92 | 12.9-15.0 | 2.0 | 2.27 |
| 20 | 65.7 | 4.5 | 16.2 | 0.90 / 0.96 | 15.4-18.5 | 3.8 | 2.25 |
| 30 | 66.5 | 10.2 | 15.9 | 0.88 / 0.94 | 14.8-19.5 | 9.0 | 2.23 |
| 40 | 47.0 | 12.1 | 18.4 | 0.93 / 0.98 | 10.5-12.8 | 12.5 | 1.56 |
| 50 | 36.1 | 11.1 | 17.2 | 0.92 / 0.97 | 8.3-10.1 | 10.6 | 1.45 |

### T4 - isl_series (workload drift)
`isl_series.py profile_export.jsonl [bucket_min=10]`: profiling-phase records grouped by request start.

| bucket (min) | llr24 C96: n / ISL mean / ISL p90 / OSL mean | llr23 C88: n / ISL mean / ISL p90 / OSL mean |
|---|---|---|
| 0 | 1640 / 104,941 / 217,804 / 1005 | 1713 / 99,437 / 185,690 / 939 |
| 10 | 1853 / 116,774 / 262,618 / 983 | 1807 / 119,769 / 261,466 / 1014 |
| 20 | 2108 / 106,633 / 260,834 / 957 | 2011 / 111,656 / 260,832 / 973 |
| 30 | 2181 / 99,074 / 207,876 / 898 | 2098 / 94,539 / 201,733 / 926 |
| 40 | 1545 / 146,963 / 287,208 / 1182 | 1628 / 141,966 / 273,181 / 1159 |
| 50 | 1338 / 166,027 / 325,807 / 1103 | 1378 / 168,951 / 309,842 / 1088 |

Same shape at both concurrencies: ISL mean 95k-120k per bucket in the first 40 min, 142k-169k in the last 20 min. Together with T3
(running falls while KV usage stays ~0.92) the pack-up reads it as fewer, longer requests fitting the fixed decode KV
pool; that reading is a correlation of the two series, not a separately tested mechanism. OSL figures come from
simulated-acceptance runs; whether OSL there matches a real-acceptance run was not checked (see
`sim-acceptance-waiver`).

### T5 - jsonl_score (independent re-scorer)
score = (sum over profiling-phase, non-cancelled records of input + output tokens) / (last `request_end_ns` - first
`request_start_ns`) / n_gpus; also TTFT p50 / p90 and ISL mean. n_gpus = 8 for the 4+4 shape (all GPUs of both legs).
Lines that do not parse as JSON (e.g. NUL-filled lines written during a disk-full window) are counted as "bad" and
skipped. Validated as in rows 1-2. Keep it validated per harness version: the formula is the client's, not ours.

### T6 - decode-step tools for DCP / matched load
- `decode_stats_dcp.py [--label L] [--interval 40] [--bench benchmark.log | --start/--end] DECODE_LOG... [--prefill
  PREFILL_LOG...]`: accepts any `[ts DP? PP? ATTN_CP? MOE_DP? TP? EP?]` prefix (a DCP decode logs `TP0 EP0`, no
  DP), `.gz` logs, the profiling window from the client's benchmark log; counts one TP rank per DP. ms/step = window
  / (lines x interval / nDP) - wall time per decode step per DP INCLUDING idle gaps. Also graph%, gen_total,
  xfer>0%, q>0%, prealloc>0%, retracted>0%, imb (per 10 s bin, max/mean of per-DP running). Validated (row 4).
- `step_quantiles.py LOG [--rank 'TP0 EP0'] [--interval 40] [--cap 10]`: step ms = (t_line - t_prev) / interval for
  consecutive decode lines of one rank (gaps > cap s dropped), p50 / p90 per running bin (1-8, 9-16, 17-24, 25-32,
  33-40, 41-64). Expects docker-log timestamps (`docker logs -t`, `...Z` prefix). Example: the DCP4 decode r5bA1
  17-24 running p50 57.3 ms vs the 22k DPA baseline e2g at 1-8 running p50 ~37 ms per rank.
- `agentx_context_load.py PATH [--phase profiling] [--bin 300] [--at ...]`: from the aiperf export, models each
  request's context as ISL + OSL x fraction of its decode elapsed; reports time-average decode rows, sum of context
  and context/row. DCP rounds: ~20.5-21.1 rows, ~180K per row, sum 3.7-3.8M (C40).
- Also in that pack-up's tool list (not copied here, not described further in the evidence): an error-phase log
  scanner and a profiler-trigger script.
- `trace_step_breakdown` (kernel profiling; not copied here): attributes each kernel of a torch-profiler trace to its
  `step[VERIFY|DRAFT|DECODE|EXTEND]` span by launch correlation and reports ms/step per category. See
  `kernel-profiling-graphs`.

### T7 - argdiff and extract_pd_stats
- `argdiff.py <log A> <log B> [labelA labelB]` parses the first `server_args=ServerArgs(...)` (or dict repr) line of
  each log and prints every differing key. It compares EFFECTIVE args (defaults and auto-adjusted values included),
  which a CLI-flag diff misses. Env differences are not in that line - diff the containers' env separately (row 8
  found env-only diffs: `MC_IB_TIMEOUT=18`, `MC_ENABLE_DEST_LOCAL_RAIL=1`, `MC_MAX_MR_SIZE=1G`,
  `HSA_USERPTR_FOR_PAGED_MEM=0`).
- `extract_pd_stats.py --prefill p.log.. --decode d.log.. [--rank DP0] [--label X] [--run-min 15] [--json out]`:
  parses only real `Prefill batch,` / `Decode batch,` lines (the `server_args` line contains the same counter
  substrings), drops decode lines with `#running-req < --run-min` and idle prefill lines, maps counters to the five
  states (prefill `#queue-req` input, `#bootstrap-req` handshake, `#inflight-req` outbound KV send; decode
  `#prealloc-req` admission, `#transfer-req` KV in, `#running-req` running, `#retracted-req` memory pressure), sums
  Mooncake `[Metrics] Transfer Engine Throughput` lines per timestamp (needs `MC_TE_METRIC=1`) and scans transfer
  error strings. Run once per configuration and compare.

### T8 - gather (pack derived outputs, not logs)
Per milestone, a gather script stages each run into a NEW directory (it refuses an existing directory): engine
config env, workers.json, result JSON, runtime env, gzipped `server_metrics_export.csv`, `hist.json`, grep'd decode
key lines (KV allocated, graph capture end, `max_total_num_tokens`, memory faults, tracebacks, accept len), the last
20 decode batch lines, prefill key lines (KV allocated, server_args), llsum / bneck / qseries / isl_series outputs,
site env files, the ledger and the scripts; it then lists any file > 4 MB. Template in `items/command`.

### T9 - the teammate's per-run report format (second-hand)
The teammate's `summarize_points` prints one Markdown row per point; code read of that script: columns = C, total
tok/s/GPU, OUTPUT tok/s/GPU, qps, successful / error requests, interactivity p50 / p90, ITL p50 / p90 (ms), TTFT
p50 / p90 / mean, E2E p90, client prompt-cache-read % (theoretical prefix hit %). Example llr37-v3 at C104:
`| C104 | 48,360 | 401.2 | 3.206 | 11,624 / 5 | 66.2 / 57.4 | 15.1 / 17.4 | 6.23 / 14.74 / 8.97 | 45.3 | 96.10%（96.64%） |`
(cross-checked against its JSON: qps mean 3.20634, 5 errors InvalidInferenceResultError, 1,155 warm-up records
dropped of 12,779). The same report adds `analyze_pd_logs` (prefill full-chunk median 380 ms, decode step ms by
the BUSIEST rank's running count: @5 29 ... @16 42 ... @24 51 ms), PP stage offsets / beats (PP0 -> PP1 median
367.9 ms) and per-PP-rank HiCache counters (computed, device / host hit, evictions, backup). The busiest-rank
binning is the method of `matched-load-step-time`.

## Environment

See `items/env/environment.md`. Python 3 stdlib only (all tools run with `python3 -I`), read-only on run
directories. Inputs produced by SGLang v0.5.21 / v0.5.22-based servers in ${IMAGE} (SGLang + local patches) and the
InferenceX AgentX client (aiperf). Ran on the tuning host against copies of the logs, or on <prefill-node> where
the run directories lived.

## Watch out

- Validate every parser once against a run with a known answer before trusting it (rows 1, 4, 5); re-validate after
  an engine or client upgrade - log formats and export schemas change.
- Two different "step ms": bneck's implied step = running x accept / gen tok/s (per line, busy only);
  decode_stats_dcp's ms/step = wall window / steps (idle gaps included); step_quantiles = line-gap / interval. Do not
  compare numbers across definitions.
- The implied step uses the logged `accept len`; under simulated acceptance that is the forced value (wiring, not
  quality).
- Window choice changes means: bneck skips 10 min after the first busy line and drops the last 3 min; qseries uses
  the client's profiling start; extract_pd_stats filters by `--run-min`. Its default 15 is per rank and per line:
  at DPA4 decode the per-rank running mean was 12-13 at C96 (T2), so the default would drop most steady lines
  (inference from the code and those numbers; set `--run-min` to ~half the per-rank running).
- Rank tags differ by shape: DPA ranks log `DP<r> TP<t>`, a PP prefill `PP<s>` (every stage repeats the batch, so
  count PP0 only), a DCP decode `TP<t> EP<t>` (no DP). bneck reads prefill `PP0` only; extract_pd_stats applies one
  `--rank` filter to both sides (an empty value disables it) - run it per side when the tags differ.
- qseries hard-codes 4 decode DP ranks; change it for another DP size.
- hist p50 / p90 are means of per-rank estimates, not pooled quantiles; use them for run-to-run comparison only.
- A score from jsonl_score is only like-for-like after it reproduced the official score of an intact run of the
  same harness; NUL-line-dropped re-processing (row 3) is NOT like-for-like.
- Whole-run means hide drift (T3/T4): read the time series before attributing a delta.
- A higher score at equal qps can be a longer mix (row 9): read ISL and qps next to the score.
- These are log statistics; they localize a stage, they do not prove a mechanism.
- Per-GPU denominators (score / n_gpus) and per-rank gauges have shape-dependent meaning under PP / DCP; see
  `metric-semantics`.

## Open directions

GLM-5.2 numbers below are priors from one model / one cluster, not rules.
- Not validated / not isolated: GLM/DSA kernel regexes of `trace_step_breakdown` (row 5); what
  `kv_transfer_total_mb` counts under DCP (T1); DCP4 "transfer-bound" readout unconfirmed by timing (row 10); the
  ISL/running drift is a correlation (T4); OSL sim vs real acceptance; hist quantiles are per-rank means; the
  teammate row's column 401.2 is unlabelled; llr51 (+1.2 % vs the C104 mean 48,204; +1.7 % vs sibling llr50)
  unreplicated.
- Where the conclusions could flip (inference): another engine version or client changes the status-line or
  export format (parsers silently miss lines); another decode DP size breaks qseries' hard-coded 4 ranks; PP or
  DCP changes rank tags and per-GPU denominators; a workload with flat ISL makes the time-series step low-value,
  a more drifting one makes run means misleading.
- If the per-run readout stops discriminating (several one-knob runs inside the +-1 % band with no stage moving),
  step back from log statistics: request-level tracing (`request-tracing`), 1-s probes (`node-probes`),
  send-boundary timing (`transfer-instrumentation`), matched-load step binning (`matched-load-step-time`) and a
  stage-by-stage gap analysis against a stronger reference (`gap-analysis-vs-reference`); then reconsider shape
  (`deployment-shape`, `shape-pd-ratio-instances`, `decode-dpa-vs-dcp`).
- Cheap analysis before a GPU run on a new model: open the engine source with LSP / serena and locate where the
  `Prefill batch,` / `Decode batch,` lines and the `per_stage_req_latency_seconds` / `kv_transfer_latency_ms`
  histograms are produced, to confirm field meaning (see `metric-semantics`, `transfer-metric-semantics`); search
  upstream issues/PRs and changelogs for changes to those log lines and metrics (no upstream thread was recorded
  for this node on GLM-5.2); re-validate each parser on one run with a known answer (rows 1, 4, 5). Decisive
  analysis: send-boundary timing found the GPU pack at 91 % of send time before the fix (`dcp-pack-fix`). Runs
  that did not discriminate: withdrawn chunk-65536 '-9.8 %' (`prefill-chunk-size`), env knobs read nowhere
  (`live-config-verification`), 1.36-1.40x op speedup = -1.5 % e2e (`fused-indexer`).

## Sources

- pack-up llrepro-c96-bottleneck (2026-10-26): README, results llr24-c96 (bneck, qseries, summary), analysis
  isl_series llr23 / llr24, scripts (llsum, bneck, qseries, isl_series, jsonl_score, argdiff).
- pack-up llrepro-ppcomm-c88 (2026-10-25): results llr21-c80 jsonl_score output; debug ledger 2026-10-25 (llr21
  rescore and validation), 2026-10-18 (NUL lines, unofficial scores), 2026-10-24 (argdiff ppda3 vs llr7).
- pack-up llrepro-c104-tail (2026-10-28): results summary (llr37r2, llr50-52), gather15 script.
- pack-ups ppdc-pp4-dcp4 (2026-10-23) and ppda-pp4-dpa4-kf (2026-10-23): summary2 script and summary.tsv.
- pack-up dcp4-pd (2026-10-22): scripts README, spec perf_layouts §4 (decode_stats validation), perf_knobs
  "Update after pdBeperf-r2" (trace_step_breakdown validation), working_process (context load), results
  step_quantiles; v0521-baseline-xnode-g3g4 pack-up (hist).
- teammate prefill-opt notes (2026-10-27): run-llr37-v3-c104 report; teammate 2p1d-v0522 scripts summarize_points
  and analyze_pd_logs (code read).
- PD bottleneck-finder skill, SGLang binding (extract_pd_stats).
- weekly report 2026-10-19..26 ("Key analysis and findings").
