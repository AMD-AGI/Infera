# Measurement discipline: is a delta real?

Completed diagnostic/reproduction procedure and selected observed outputs.

What this node is: the measurement method of the PD-AgentX tuning campaign, i.e. the rules that decide whether a measured difference between two runs is a lever effect, noise, a protocol artifact, a confound or a metric artifact. It is a parent handoff: one child handoff (`warm-stack-protocol`) plus five sub-items written inline below (`one-variable-discipline`, `live-config-verification`, `noise-replicates`, `judge-beyond-score`, `metric-semantics`).

Where it applies: every run of every phase, on any model, any PD shape. It matters most for closed-loop agentic benchmarks (InferenceX AgentX via aiperf), where the request mix is an output of the system (mean ISL 118.7k-122.2k across the C96-C104 runs of the best-stack family; -6.0 % between llr1 and llr2) and where most single levers late in a campaign are worth 0.5-2 %, i.e. inside or at the edge of the run-to-run spread.

Transferability: **[agnostic]**. The concrete metric names and the gauge traps are SGLang / InferenceX examples (**[agnostic, SGLang examples]**); the noise numbers are GLM-5.2 on MI355X and must be re-measured.

Takeaway for a new model (in this order): 1. Before tuning, measure your noise floor: 2-3 unchanged replicates of the reference on the same nodes, and fix one run protocol (fresh vs warm, window length). On GLM-5.2, same-config replicates on the same node pair spread +-0.1 % to +-1 % at C80-C104 (4+4 cross-node), but node-to-node with identical argv reached -9.3 %, and in one same-node series the warm second run scored 7.6-12.6 % above the fresh first run (child `warm-stack-protocol`). 2. Change one variable per run against a named reference, and prove it mechanically: render the full launch command (dryrun) and token-diff it against the reference's rendered command; the diff should show only the intended knob (exploratory multi-variable runs are fine when labelled non-attributable). 3. After bring-up, verify the knob reached the process and the code path engaged (live `/get_server_info`, container env, component startup config line, a per-rank "active" log line). Several "proven" knobs were no-ops. 4. Judge by qps, ISL, TTFT/TPOT, cache-hit parity and stage histograms, not by the score alone: A score change can reflect a different request and length mix; compare the same workload boundary. 5. Know what each metric measures before reading it (dead gauges, event-driven gauges, denominators that lie under PP/DCP, hit-counter semantics that changed between versions). 6. Keep a gain only if it exceeds the measured spread and survives a replicate (or same-sign secondary metrics); otherwise label it neutral / unresolved.

## Source and conditions

Original recorded handoff: `measurement-discipline`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| warm-stack-protocol (child): e2g A2 vs A1, same-node P4D4 C40 | 22114 | e2g A1 19,640 |
| llr35 / llr35r C96 | 47897 | mean of 2 |
| llr14 config x3 C80 (llr14 / llr14r / llr19) | 42689 | mean of 3 |
| llr21 config x3 C80 (llr21 / llr21r / llr22) | 43399 | mean of 3 |
| same-node v0.5.21 C56 A2 baseline on 3 nodes | 21289 | mean of 3 |
| llr2 = llr1 + decode mem 0.95, C80 (judge beyond score) | 35997 | llr1 37,392 |
| teammate: aggregated v0.5.22 C48, same config on two nodes (second-hand) | 31931 | 33,098 |
| C32 vs C40 (six variables changed) | 20711 | C32 12,448 |

## Procedure

Decision guide: which part applies when, in what order (commands in `items/command`). The steps are guidance and a
minimum bar, not a gate: adapt them to your harness, skip what does not apply, and do not spend runs or tokens
polishing trivia (header wording, table formats). The parts that protect correctness of a verdict are the token diff,
the live check that the knob engaged, simulated acceptance never reported as correctness, and no cross-node or
cross-protocol single-run comparisons.

| Order | When | Part | What to do | Measured effect / why on GLM-5.2 |
|---|---|---|---|---|
| 0 | before any costly run (a new lever, a long window, a replicate set) | analysis first | read the code path that implements the knob and the metric you will judge it by, search upstream issues/PRs and changelogs, read existing logs/traces/metrics; name the hypotheses and run only if the run can tell them apart (see "Open directions") | no-op knobs (env read nowhere, module path absent) and the dead prealloc gauge were each found by a grep/code read, at no GPU cost |
| 1 | once, before the first A/B (and after any image / node / shape change) | `noise-replicates` | 2-3 unchanged replicates of the reference on the same nodes; record score AND qps spread | same-node +-0.1 % .. +-1 % (C80-C104); node-to-node up to -9.3 % with identical argv |
| 2 | once, before the first A/B | child `warm-stack-protocol` | run A1 (fresh) -> flush -> A2 on one stack, restart, A1 again; pick one protocol and label every result with it | same-node A2 > A1 in 27 of 29 pairs (-3.6 % .. +13.4 %); cross-node pairs mixed (-2.5 % .. +2.0 %) -> fresh A1-only rounds |
| 3 | every run, before launch | `one-variable-discipline` | new site/config file = parent + one change, header names parent and change; dryrun render; token-diff vs the parent's dryrun | 0 unintended changes by construction; caught knobs that never reached the process |
| 4 | every run, after bring-up, before the bench | `live-config-verification` | audit live server args + container env + router config + per-rank engagement lines; log census of failure signatures | no-op knobs found: an env read nowhere, a module path absent, a presence-only env, a renamed env |
| 5 | every run, after the bench | `judge-beyond-score` + `metric-semantics` | read score, qps, ISL, TTFT p50/p90, TPOT, gpu/cpu hit, stage histograms (KV transfer, prefill queue, decode prealloc wait); recompute per-chip from total and the real GPU count | llr2: score -3.7 % but qps +2.4 %, TTFT p90 -36 % (mix 6 % shorter) |
| 7 | whenever a claim is corrected | ledger | append an explicit CORRECTION entry; re-check summaries built on the old claim | corrections recorded: shim overflow, R2 ownership, MC_* envs, dcpx6 KV tokens, ... |

Knobs (this node has no engine knob; these are the measurement parameters, values as run):

| Item | Value on GLM-5.2 |
|---|---|
| Client | InferenceX `918524ff`, aiperf 0.12.0, scenario `inferencex-agentx-mvp`, dataset `semianalysisai/cc-traces-weka-062126` |
| Window / warm-up / seed | `--benchmark-duration 3600`, `--warmup-requests-per-lane 10`, `--random-seed 42` |
| Score | `request_metrics.throughput.per_gpu.total_tput_tps`, PD = total / (prefill GPUs + decode GPUs); verify the denominator |
| Per-run summary fields | score, `request_metrics.qps.mean`, `tokens.input.mean` (ISL), `latency.ttft.p50/p90`, `latency.tpot.mean`, `server_metrics.cache.gpu_cache_hit_rate` / `cpu_cache_hit_rate`, `request_accounting.records_error_dropped`, stage histograms from `server_metrics_export.csv` (prefill `kv_transfer_latency_ms`, `per_stage_req_latency_seconds{prefill_transfer_kv_cache}`, `queue_time_seconds`, decode `per_stage_req_latency_seconds{decode_transferred}`) |
| Experiment file | one `site.env` per run: exports for nodes, image, devices, `PREFILL_EXTRA_ARGS`, `DECODE_EXTRA_ARGS`, `PREFILL_ENV_EXTRA`, `DECODE_ENV_EXTRA`, `DECODE_MOUNT_EXTRA`, `CONC`, `DURATION`; extra args appended after kit defaults (last wins) |
| Simulated acceptance | `SGLANG_SIMULATE_ACC_LEN=3.61` (EAGLE K5) / `2.99` (K3); throughput only, never correctness |

Typical procedure per run: (for a costly or new lever) analysis step 0 with named hypotheses -> write the site file
(parent + one change) -> `dryrun` -> token-diff vs parent ->
launch -> census (logs) + live audit (server_info, docker inspect, router config) -> smoke -> bench -> one-line summary
row (score, qps, ISL, TTFT, TPOT, hits, errors, stage p50/p90) -> decision rule -> ledger row (run id, parent, change,
result, status). `items/command` has each step as a function with placeholders. When about three consecutive
kept-or-neutral one-knob runs each gain less than ~2x the noise band (GLM-5.2: < ~2 %), and every ~5 scored runs
regardless, stop adding knobs and re-diagnose (see "Open directions"); keep some budget for
exploratory, structural runs.

## Applicability

Measurement method from GLM-5.2-MXFP4 PD serving on MI355X with the InferenceX AgentX client (aiperf 0.12.0, 3600 s window, 10 warm-up requests per lane, seed 42): TP4/DPA4 P4D4 runs, mostly same-node, on SGLang v0.5.19- and v0.5.21-based images and 4+4 cross-node runs (PP4 x TP1 prefill, TP4/DPA4 decode) on the v0.5.22-based image, all with simulated MTP acceptance, plus second-hand teammate rows. The rules are engine-agnostic and the metric names are SGLang and InferenceX examples. The noise band (same-pair replicates within about +-1 % at C80-C104) must be re-measured for each model, node pair and operating point.

## Watch out

1. Simulated acceptance (`SGLANG_SIMULATE_ACC_LEN`) measures throughput only, and the generated text is garbled by design. Never report a simulated-acceptance result as correctness.
2. Compare runs only within one protocol and window length: a warm second run on a stack scored above the fresh first run in most same-node pairs, and 1800 s and 3600 s windows do not read alike. Label every result with its protocol (child `warm-stack-protocol`).
3. Never compare single runs across nodes or image builds: identical argv on two nodes differed far beyond the same-pair replicate spread, and an empty argv diff does not cover node, build, cache location, mounted files or foreign processes. The spread grows near saturation, so re-measure it at each operating point and treat opposite-sign single replicates as no established effect.
4. Diff the rendered or live command against the parent, not the recipe text: a generic `EXTRA_ENV` was never read, inherited plain assignments in a sourced config cleared earlier overrides, and a queue pick can run an older site file. Record the parent from what actually ran.
5. Require a positive engagement line per lever from the live process. `/get_server_info` holds CLI arguments only (env needs `docker inspect`), and the no-op knobs included an env read nowhere, a patched module path absent from the image, a presence-only getenv (`=0` still on) and an env renamed between builds; a generic log line such as an `[aiter]` import does not prove a specific backend.
6. Derive audit expectations from the launch config: audits with hard-coded expectations stopped deliberate changes and cost three or more bring-ups, and engine fields change meaning between versions (v0.5.21 reports `dp_size=1` with `attn_dp_size=4` under DP attention).
7. Judge beyond the score. The closed-loop mix is an output, so a lower score can hide a higher qps with a shorter mix; prefix-hit parity must hold before comparing, and at saturation percentile TTFT can fall because fewer or shorter requests completed.
8. Know what each metric measures before reading it: `pending_prealloc_token_usage` is a dead gauge, several decode pool gauges are event-driven, resident KV near 100 % is not exhaustion, hit counters changed semantics in v0.5.22 (GPU plus host hit can exceed 100 % with `write_back`), and per-GPU denominators and JSON topology fields are wrong under PP or DCP. Recompute per-chip throughput from total tok/s and the real GPU count.
