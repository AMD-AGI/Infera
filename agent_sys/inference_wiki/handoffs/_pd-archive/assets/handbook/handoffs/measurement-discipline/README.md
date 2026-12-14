# Measurement discipline: is a delta real?

## Purpose

What this node is: the measurement method of the PD-AgentX tuning campaign, i.e. the rules that decide whether a
measured difference between two runs is a lever effect, noise, a protocol artifact, a confound or a metric artifact.
It is a parent handoff: one child handoff (`warm-stack-protocol`) plus five sub-items written inline below
(`one-variable-discipline`, `live-config-verification`, `noise-replicates`, `judge-beyond-score`, `metric-semantics`).

Where it applies: every run of every phase, on any model, any PD shape. It matters most for closed-loop agentic
benchmarks (InferenceX AgentX via aiperf), where the request mix is an output of the system (mean ISL 118.7k-122.2k
across the C96-C104 runs of the best-stack family; -6.0 % between llr1 and llr2) and where most single levers late in a campaign are worth 0.5-2 %, i.e. inside or at the
edge of the run-to-run spread.

Transferability: **[agnostic]**. The concrete metric names and the gauge traps are SGLang / InferenceX examples
(**[agnostic, SGLang examples]**); the noise numbers are GLM-5.2 on MI355X and must be re-measured.

Takeaway for a new model (in this order):
1. Before tuning, measure your noise floor: 2-3 unchanged replicates of the reference on the same nodes, and fix one
   run protocol (fresh vs warm, window length). On GLM-5.2, same-config replicates on the same node pair spread +-0.1 % to
   +-1 % at C80-C104 (4+4 cross-node), but node-to-node with identical argv reached -9.3 %, and in one same-node series
   the warm second run scored 7.6-12.6 % above the fresh first run (child `warm-stack-protocol`).
2. Change one variable per run against a named reference, and prove it mechanically: render the full launch command
   (dryrun) and token-diff it against the reference's rendered command; the diff should show only the intended knob
   (exploratory multi-variable runs are fine when labelled non-attributable).
3. After bring-up, verify the knob reached the process and the code path engaged (live `/get_server_info`, container
   env, component startup config line, a per-rank "active" log line). Several "proven" knobs were no-ops.
4. Judge by qps, ISL, TTFT/TPOT, cache-hit parity and stage histograms, not by the score alone: a -3.7 % score
   (decode mem 0.95) had +2.4 % qps and -36 % TTFT p90 because the mix was 6 % shorter.
5. Know what each metric measures before reading it (dead gauges, event-driven gauges, denominators that lie under
   PP/DCP, hit-counter semantics that changed between versions).
6. Keep a gain only if it exceeds the measured spread and survives a replicate (or same-sign secondary metrics);
   otherwise label it neutral / unresolved.

## Tree position

- Parent handoff: `methodology` (Methodology: tuning flow, measurement discipline, bottleneck localization), under
  `root`.
- Child handoffs: `warm-stack-protocol` (Fresh vs warm stack protocol (A1 fresh, flush, A2 scored)).
- Sub-items covered inline (non-handoff descendants): `one-variable-discipline`, `live-config-verification`,
  `noise-replicates`, `judge-beyond-score`, `metric-semantics` (see "Sub-items").
- Cross-links (edges of this node in tree.final.json): `used-by -> tuning-flow`, `related -> bottleneck-localization`,
  `related -> score-anatomy`.
- Edges of the inline sub-items: `judge-beyond-score`: `related -> score-anatomy`; `metric-semantics`:
  `related -> transfer-metric-semantics`.
- Incoming edges (other nodes -> this branch): `tuning-flow uses -> measurement-discipline` and
  `uses -> warm-stack-protocol`; `campaign-process related -> measurement-discipline`;
  `score-anatomy measured-by -> judge-beyond-score`; `analysis-toolkit serves -> judge-beyond-score`;
  `kf-decode-overlay verified-by -> live-config-verification`; `mooncake-ionic-limits related ->
  live-config-verification`; `transfer-metric-semantics related -> metric-semantics`; `prefill-mtp-seed explains ->
  warm-stack-protocol`; `workload-characterization related -> warm-stack-protocol`.
- See also (not edges): `shell-harness-traps` (config-layering and queue traps that break single-variable claims),
  `matched-load-step-time` (under `bottleneck-localization`).

## How to run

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
| 6 | every run | decision rule | keep if gain > measured spread AND (replicate agrees OR secondary metrics move the same way without overlap); else neutral / unresolved; replicate only candidates near the best | llr13 (+0.9 %) and llr14 (+0.35 %) declared inside noise; llr21 kept on 3-run mean +1.7 % + TTFT p90 non-overlap |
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

## Result

Status of this node: **method**. Evidence: mixed (experiments, code reads, second-hand teammate measurements, labelled
per row). Unit: AgentX total tok/s per GPU ("tok/s/chip"), simulated acceptance (no correctness claim).

### Headline results of the child and the inline sub-items

| Part | Headline (GLM-5.2) | Reference | Status | Evidence |
|---|---|---|---|---|
| `warm-stack-protocol` (child) | e2g A2 (warm, 2nd run after flush) 22,114 vs A1 (fresh) 19,640 = +12.6 %, same-node P4D4 C40 | same stack's A1 | method (protocol adopted, later replaced by fresh A1-only rounds) | experiment |
| `noise-replicates` | best stack llr37 x3 at C104: 48,713 / 48,103 / 47,795, mean 48,204, +-1 %; qps 3.19-3.21 | mean of 3 | method | experiment |
| `noise-replicates` | identical argv, two nodes, C56 A1: 21,766 vs 19,746 / 19,650 (-9.3 %), cause unknown | one node | open | experiment |
| `judge-beyond-score` | llr2 (decode mem 0.95): 35,997 (-3.7 %) but qps 2.619 vs 2.557 (+2.4 %), ISL 109,075 vs 116,043 (-6.0 %), TTFT p90 6.51 vs 10.14 s | llr1 37,392 | info (ambiguous, not adopted then; user: 0.95 is not a bad point) | experiment |
| `one-variable-discipline` | C32 12,448 vs C40 20,711 differed in six variables: not a concurrency sweep | - | info | experiment |
| `live-config-verification` | no-ops found: `<OWNER>_KF_FUSED_INDEXER=1` (module absent on that image), `TOPK_FORCE_PATH=one` (path never called), `MC_DISABLE_HIP_TRANSPORT` / `MOONCAKE_DISABLE_HIP_DMABUF` (read nowhere); 3 of 4 peer-kit env deltas inert | - | info | experiment / code-read |
| `metric-semantics` | AgentX JSON metadata gave per_gpu = total/5 for a PP4xTP1 prefill + TP4 decode (teammate-kit runs S1-S3; must be /8); `decode_dcp_size` reads 1 for DCP4 | recompute from total | fixed | experiment |

### Noise band table (all replicates found; n per row)

| Setting | Values (tok/s/chip) | Spread | n | Date | Evidence |
|---|---|---|---|---|---|
| same-node P4D4 v0.5.21 C40, fresh stacks, one node; near-identical configs (e2i +debug agent, e2j +host variant / graph bs, e2e/e2f +chunk 65536 / transfer fix) | 19,335 .. 20,371 (e2g A1, e2i R1, e2j R1, e2e, e2f) | ~5 % range | 5 | 2026-10-10..12 | experiment |
| same-node P4D4 v0.5.21 C40, warm (A2) on one node (e2g family, near-identical configs as above) | 22,114 / 21,921 / 21,696 / 21,681 | 2.0 % range (about +-1 %) | 4 | 2026-10-11..12 | experiment |
| same-node P4D4 v0.5.21 C56 A2 baseline, 3 nodes | 21,814 / 21,538 / 20,516, mean 21,289 | -3.6 .. +2.5 % | 3 | 2026-10-21 | experiment |
| same-node P4D4 C56 A1, identical argv, 2 nodes | 21,766 vs 19,746 / 19,650 | -9.3 % | 3 | 2026-10-18 | experiment |
| 4+4 cross-node C80, llr14 config (llr14 / llr14r / llr19) | 43,043 / 42,366 / 42,659, mean 42,689 | -0.8 .. +0.8 %; 1.6 % pairwise | 3 | 2026-10-25 | experiment |
| 4+4 cross-node C80, llr21 config (llr21 / llr21r / llr22) | 42,983 / 43,716 / 43,497, mean 43,399 | about +-0.9 % | 3 | 2026-10-25 | experiment |
| 4+4 cross-node C96, llr35 / llr35r | 47,843 / 47,950 | +-0.1 % | 2 | 2026-10-27 | experiment |
| 4+4 cross-node C104, llr37 / llr37r / llr37r2 (best stack) | 48,713 / 48,103 / 47,795, mean 48,204 | +-1 %; qps +-0.1 % | 3 | 2026-10-28 | experiment |
| 4+4 garble-free settings C104, llr45 / llr45r | 42,186 / 37,919 | -10 % | 2 | 2026-10-27 | experiment |
| teammate, aggregated (non-PD) v0.5.22 C48, same config on 2 nodes | 33,098 vs 31,931 | -3.5 % | 2 | 2026-10-20 | second-hand |

Labels: `llr<N>` = runs of our 4+4 series (PP4xTP1 prefill on `<prefill-node>` -> DP-attention-4 decode on
`<decode-node>`, built on a reproduced teammate kit); `llr37` = the best stack; `r` suffix = unchanged replicate.
`e2g`, `idxf1*`, `ofg*` = same-node v0.5.21 series. Policy derived: treat < ~1-2 % as unresolved on the 4+4 stack
(< 0.5 % neutral), < ~3 % on the same-node series, never compare single runs across nodes.

### Runs where the discipline changed the verdict

| Run (label) | Naive reading | After discipline | Rule used | Evidence |
|---|---|---|---|---|
| llr2 = llr1 + decode mem 0.95, C80 | -3.7 %, reject | qps +2.4 %, TTFT p90 -36 %, ISL -6.0 %, decode KV 3.19 M vs 3.00 M tokens/rank: ambiguous, mix-driven | judge-beyond-score | experiment |
| llr51 = llr37 + decode mem 0.96, C104 | 48,806, +1.2 %, best ever | qps 3.208 flat, ISL +1.5 %, inside +-1 % spread: candidate, replicate (llr51r) not run | noise + judge | experiment |
| llr13 / llr14 increments | +0.9 % / +0.35 % | inside noise: neutral-kept | noise | experiment |
| llr21 (prefill PP comm overlap) | +1.7 % on a mean of 3 | kept: TTFT p90 6.6-7.2 s vs 9.0-10.1 s, no overlap between sets | noise + judge | experiment |
| "v0.5.21 image gain" 22,114 vs 21,032 | +5.1 % | warm A2 vs fresh; fresh vs fresh -6.6 % | warm-stack-protocol | experiment |
| e1c (HiCache ratio 1.5) 21,048, lowest TTFT 5.14 s | "large host pool may cost TTFT" | recipe also changed decode mem 0.85 + three DSA indexer knobs: not attributable | one-variable | experiment |
| hc50 (`--hicache-size 450 -> 50`) | single-variable by token diff | node, image build, cache location, date and a foreign container also differed: node-confounded | one-variable | experiment |
| S0 / tw90 single replicates | +2.4 % / +1.7 % at A1 | A2 -1.3 % / -2.3 %: no consistent effect | noise | experiment |
| "node X is 3.7 % faster" (teammate) | node effect | cross-day cross-image comparison; same-config same-window gave -3.5 %, opposite sign | noise | second-hand |
| C96 TTFT p50 44.67 s vs C72 85.21 s | C96 better | 808 vs 1996 requests profiled, shorter ones: mean 418.61 s is the honest number | judge (quantiles + completions) | experiment |
| llr40 (decode dp-lm-head) | -3.1 % | also prefill GPU prefix hit 0.43 -> 0.33, unexplained: hit parity broken | judge (hit parity) | experiment |

## Environment

- Hardware: nodes with 8 x AMD Instinct MI355X (gfx950). Same-node series: one `<tuning-node>` per round (prefill
  GPU0-3, decode GPU4-7, KV over XGMI via Mooncake HIP transport). Cross-node 4+4 series: `<prefill-node>` GPU4-7 ->
  `<decode-node>` GPU4-7, Mooncake RDMA, 8 rails registered. Teammate rows: other nodes of `<cluster>`.
- Software: `${IMAGE}` (SGLang v0.5.21-based ROCm image + local patches; sglang 0.5.21.dev20261008+g11b1fb21de) for the
  same-node series; `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches, Infera router with
  `--decode-input-demand`) for the 4+4 series. Client InferenceX `918524ff`, aiperf 0.12.0.
- Model: GLM-5.2 MXFP4 at `${MODEL_DIR}` (DSA sparse attention, MoE 256 routed experts, one NextN MTP layer as EAGLE
  draft). Details in `items/env/environment.md`.

## Watch out

- Simulated acceptance (`SGLANG_SIMULATE_ACC_LEN`) makes every number here throughput only; never present it as
  correctness. Garble-free settings were less stable run-to-run (llr45 vs llr45r -10 %).
- The noise band depends on the operating point (it grew near saturation, C104) and on the node pair; re-measure it
  after any structural change. 2-3 replicates per config is a small sample.
- The node-to-node -9.3 % and the AgentX gpu_hit swing (0.37-0.50 while the prefill log hit stays 0.963-0.966) are
  unexplained (open).
- A token diff of the argv does not prove a single variable: node, image build, cache location, mounted files, date
  and foreign processes are not in it.
- An audit with hard-coded expectations blocks deliberate changes (3+ bring-ups lost); an audit rule written for one
  config grammar can false-fail on another (2 of 95 FAIL, stack healthy).
- Benchmark metadata (`tp`, `prefill_tp`, `prefill_pp`, `decode_dcp_size`, `is_multinode`) can be wrong; take topology
  from the launch commands and the router's worker list.
- Details and the full trap list in `items/watchout`.

## Open directions

GLM-5.2 numbers here are priors, not rules. Not tried or not isolated around this node:
- Node-to-node -9.3 % with identical argv (cause unknown); a same-window A/B of the two nodes was named as the answer, not run.
- AgentX gpu_hit 0.37-0.50 vs prefill log hit 0.963-0.966 (open). Recorded but not followed up: in llr7r the hit tokens
  fell 7.7 % while the `prompt_total` denominator rose 23 % (4.425G vs 3.604G), and the `--server-metrics` URL order
  differed between runs. ATOM 94.4 % vs our 63.7 % / 57.5 % prefill hit: definitions not shown equal.
- llr51 (+1.2 %, inside spread) replicate not run; the JSON-override mechanism test (apply `false`, expect False) not run;
  inherited mitigation envs never A/B-tested; the double `/metrics` render item (ledger PR-2) open, not measured.
Where the conclusions could flip (inference): the +-1 % band and the "< 1-2 % unresolved" threshold belong to one
4+4 stack at C80-C104 with simulated acceptance; with the garble-free settings (llr45 vs llr45r -10 %, still simulated
acceptance), with real acceptance (never scored e2e), another engine version
(hit-counter semantics changed in v0.5.22), a shorter window (1800 s ~6 % lower) or another node pool, re-measure them.
If one-knob runs keep landing in the band: stop stacking knobs, re-locate the binding stage (`bottleneck-localization`,
`matched-load-step-time`), check whether the mix moved (`score-anatomy`, `workload-characterization`), and go back to
structural options in `tuning-flow` (shape, P:D ratio, decode layout).
Cheap analysis before a GPU run (no GPU needed):
- Knob reaches the code: grep the image for the env/flag name, read its parser (e.g. Mooncake `config.cpp` getenv
  presence check; SGLang `environ.py` `EnvBool` defaults; `model_hook.py` set-if-unset); positive engagement log line.
- Metric means what you think: open the gauge's writer with LSP/serena (`metrics_collector.py` declares
  `pending_prealloc_token_usage` with no assignment; decode fields in `metrics_reporter.py`, `decode.py`,
  `pool_stats_observer.py`); compare against log lines once per stack.
- Upstream: no GitHub issue/PR is cited in this node's evidence; search the engine's issues/PRs and changelog for the
  metric or env name (the v0.5.22 hit-counter change is the kind of entry to find first).
- Decisive vs unnecessary: if the code read shows the knob is inert or the expected delta is below the measured band,
  skip the run (or run it only as a replicate); run it when the hypotheses predict deltas larger than the band.

## Sub-items

### one-variable-discipline: one variable per run vs a named reference (dryrun + token diff + ledger)

[agnostic] Measured / observed on GLM-5.2:
- Two points that differ in six variables are not a sweep: C32 (12,448) -> C40 (20,711) changed concurrency, prefill
  HiCache, max-running/graph BS 64 -> 128, JIT grouped-topk, IndexShare workaround removal, warm-up 1 -> 10 per lane and
  duration 1200 -> 3600 s (2026-09-18). The pack-up forbids reading the gap or the 29 % better TTFT as any single
  knob's effect.
- Hidden variables: e1c (presented as HiCache ratio 1.5 = 154 GB; 21,048, lowest TTFT 5.14 s) also set decode mem
  0.85, `index_share_for_mtp_iteration=false`, `DSA_FUSED_INDEXER=off`, `AITER_FUSED_FP8_INDEXER_WRITER=off`.
- Diff the proven run's live command, not its README knob list: a recipe named
  `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` in a generic `EXTRA_ENV` that the engine script never read (it only read
  `PREFILL_EXTRA_ENV` / `DECODE_EXTRA_ENV`); the "proven" run's engine log had 0 matches. The short validation never
  filled past chunk 0, so the resulting bug stayed latent.
- Same argv on another node or image build is not single-variable (hc50: tokdiff showed only `--hicache-size 450 ->
  50` plus IPs/mounts, but node, image build ID, cache location, date and a foreign looping container differed).
  Closing measurement = the reference config on the new node.
- Mechanism used for every round from 2026-10-12: a dryrun renders the full docker/engine argv+env per leg without
  starting anything; a token diff against the reference dryrun (round tag normalised) must show only the intended
  delta plus node/IP/path lines (examples recorded: pf90 vs q1 = mem 0.88 -> 0.90 + paths/IP; tw90 vs pf90 = only
  `--tokenizer-worker-num 4`; ppda1 -> ppda2 = only the kernel-overlay mount/env). Reruns are confirmed by an empty
  engine diff. Where several things changed (pc48b: 4 variables; dpax1 vs g3x1) results were marked
  non-attributable.
- Layering: each experiment is one small site file that sources (or copies) its parent and changes one thing, with a
  header naming the parent and the ONLY change; extra args are appended after kit defaults so they win. Kit and
  overlay md5 files freeze provenance; patches are kept as `.patch` next to the configs (also seen in a teammate's
  kit). Trap: boilerplate header lines go stale (a header said "C80 3600 s" while `CONC=104`).
- Inherited plain assignments: a config that assigns `JSON_MODEL_OVERRIDE_ARGS=""` unconditionally cleared an override
  set before sourcing (hit twice; caught only by sourcing the final config and reading values back). Queue race: a
  site file edited after the queue picked it ran the old content (llr34 ran on the llr32 base). Both are in
  `shell-harness-traps`; record each run's actual parent from what ran.
- Inherited mitigations: the base harness carried env defaults never A/B-tested (`SGLANG_ENABLE_FAILED_SESSION_PROBE=1`
  interval 30 s, `MC_DISABLE_HIP_TRANSPORT=1`, `MOONCAKE_DISABLE_HIP_DMABUF=0`, `SGLANG_OPT_USE_TOPK_V2=false`,
  `NCCL_IB_DISABLE=1`, `MC_ENABLE_DEST_DEVICE_AFFINITY=1`, `RDMAV_FORK_SAFE=1`, router overlap weights 20.0 / 2.0).
  Keep them on an explicit list labelled "inherited, unmeasured" and A/B each when the base changes (status open).
- Ledger corrections are explicit entries, not silent edits (recorded: shim overflow lines wall/span 1.46 -> 1.00;
  "decode tokenizer workers drop logs" was the warm-up phase; R2 router ownership; MC_* envs were kit defaults; dcpx6
  decode KV tokens 8,869,120 not ~9.8 M; a run stop that did not happen).

### live-config-verification: verify the knob reached the process and the code path engaged

[agnostic] Measured / observed:
- Which artifact records what: `/get_server_info` holds CLI server args only; container env vars (e.g.
  `SGLANG_SIMULATE_ACC_LEN`, `SGLANG_OPT_USE_TOPK_V2`) live only in the emitted docker command / `docker inspect`. A
  draft cited server_info for an env var; a cold-read pass caught it.
- A live audit before a 2.5 h run checked container argv and live server_info on both legs (DSA backends, top-k
  backend, override JSON, HiCache prefill-only, decode custom-AR, MTP args, TP/DP/DPA, ports, caches): 9 pass + 1
  "pass with limit".
- The benchmark wrapper refused to run when live `max_running` (256) differed from the config (128): the value had
  been raised only on a launch command line; fixed at the config.
- Proof must discriminate: `AutoConfig.from_pretrained` reads the checkpoint config (already `true`) and cannot prove a
  `--json-model-override-args` override; test in the direction that differs from the default (not run, open). An
  `[aiter] import` log line is not evidence for a triton DSA backend; even libtriton mapped into the live process
  cannot separate DSA-triton from other triton users.
- No-op knobs found (log/grep/code read): `<OWNER>_KF_FUSED_INDEXER=1` on the v0.5.22-based image (patched module path
  absent; the run became a replicate; worked later after a module-path alias fix, llr42); `TOPK_FORCE_PATH=one` (the
  image never calls that aiter top-k); `MC_DISABLE_HIP_TRANSPORT`, `MOONCAKE_DISABLE_HIP_DMABUF` (read nowhere).
  Peer-kit env list: `SGLANG_ROCM_FUSED_DECODE_MLA=0` (default False already), `SGLANG_OPT_USE_TILELANG_INDEXER=1`
  (set True if unset), `SGLANG_OPT_USE_JIT_NORM=0` (string absent from the image): 3 of 4 inert; only
  `--disable-custom-all-reduce` changed behaviour.
- Defaults and presence checks: Mooncake `MC_ENABLE_DEST_DEVICE_AFFINITY` is a getenv existence check, so `=0` still
  enables it (unset to disable); enabling `MC_ENABLE_HCA_PEER_AFFINITY` with it reports an error and disables both
  (code read, version-specific, teammate source). `SGLANG_DP_USE_REDUCE_SCATTER=1` was proposed as a fix but already
  defaults True on HIP; a code comment ("set to 0 to restore") disagreed with the default `0` (teammate, v0.5.22).
- Env names drift between builds: our harness enabled the router feature with `INFERA_R2_DECODE_DEMAND=on`; the
  router binary of the v0.5.22-based image contains 0 occurrences of that string and 1 of
  `INFERA_DECODE_INPUT_DEMAND` (inference that our env would be ignored there, not tested). The verified check is the
  router startup `Config` line (`decode_input_demand: On`).
- A launch snapshot with `Cmd` but no `Env` cannot prove an env var was unset; read the container json plus the
  image's env default resolution (teammate, second-hand).
- Harness gates (kept): dryrun -> token diff -> GPU-idle gate (< 400 MiB twice) -> prefill then decode -> router ->
  census (log greps with `strings`: HCAs found, transport installs, `Invalid arg`, `hipIpc failed`, OOM/Traceback,
  fused-indexer ON lines, host pool sizes, NCCL lines after fired-up = eager-fallback counter, want 0) -> audit
  (server_info + docker inspect vs config, PASS / FAIL / ABSENT, exit 1 on FAIL) -> smoke -> bench.
- Audit traps (fixed): same mount in `PREFILL_` and `DECODE_MOUNTS_ADD` tripped a role-only rule (2 FAIL of 95, stack
  healthy; fix: both-leg mounts in one shared list); hard-coded expectations (decode `disable_custom_all_reduce=True`,
  prefill `speculative_algorithm None`, wrapper `mtp=False`) each stopped a round when the knob changed deliberately
  (3+ bring-ups of ~30 min). Derive expectations from the same config that renders the launch. v0.5.21 reports
  `dp_size=1, attn_dp_size=4` for `--dp-size 4 --enable-dp-attention`; the validator had to compare `attn_dp_size`.

### noise-replicates: noise floor and replicate policy

[agnostic] Numbers in the noise band table above. Policy as practised:
- Measure the band early with unchanged replicates of the reference on the same nodes; re-measure at each new
  operating point (spread grew near saturation).
- Opposite-sign single replicates (S0 A1 +2.4 % / A2 -1.3 %; tw90 +1.7 % / -2.3 %) mean no established effect.
- 4+4 stack: < 0.5 % neutral, < ~1-2 % unresolved; keep only with a replicate or same-direction secondary metrics
  without overlap (llr21 TTFT p90). qps is tighter than the score (+-0.1 % vs +-1 % at C104); read both.
- Same-node v0.5.21: single-run deltas inside +-3 % (prefetch step 2 21,342; hipxfer shim 21,280) are not results.
- Never compare single runs across nodes; when forced onto another node, also run the reference there.
- Machine time: replicate only candidates near the best (llr35r, llr37r, llr37r2), not every run.

### judge-beyond-score: judge a change by qps, ISL, TTFT/TPOT, hit rates and stage histograms

[agnostic] Measured / observed:
- Closed-loop mix varies > 3 % between runs (mean ISL 118.7k-122.2k across C96-C104 runs of one stack family; llr2 vs llr1 -6.0 %). llr2: score -3.7 %, qps +2.4 %, ISL
  -6.0 %, TTFT p90 -36 %. llr51: score +1.2 %, qps flat, ISL +1.5 %.
- Prefix-hit parity first: a same-node vs cross-node comparison was accepted only because server GPU hit was within
  0.3 points (94.22 % vs 93.91 %) and theoretical hit 97.48 % vs 97.45 %; an earlier comparison came out 0.52x and was a
  cache-hit artefact.
- Compare client-side numbers (`agentx_conc*.json`) plus per-stage histograms over the measured window; server `.prom`
  snapshots are cumulative and include warm-up. Log-line binning (10 s) and `/metrics` sampling (5 s) differ in
  method; do not mix them.
- Quantiles, not means, per stage (teammate, second-hand): a backend change moved TTFT p50 -24.18 % and p90 -32.25 %
  with ITL p90 flat; another moved ITL p50 down and TTFT p90 up (+2.13 %). At saturation a falling TTFT p50 can be a
  survivor artifact (C96 p50 44.67 s vs C72 85.21 s with 808 vs 1996 requests profiled).
- Output vs total throughput (teammate): total tok/s counts cache-hit input tokens; output tok/s +3.06 % with output
  length +2.93 % and completions +0.13 % is longer generation, not capacity. Report completions, ISL / OSL, output and
  total tok/s.
- Matched request pairs (teammate): pair by conversation / turn / trace id with a tolerance fixed before the result
  (input diff <= 8 tokens and <= 0.1 %, identical output length; e.g. 9,091 pairs), to separate mechanism from mix.
- Cross-node vs same-node claims: check the transfer-stage histograms, not only the score.

### metric-semantics: metric and gauge semantics traps

[agnostic, SGLang / InferenceX examples] Observed:
- Dead gauge (code read, v0.5.21-based image): `sglang:pending_prealloc_token_usage` is declared and exported but never
  assigned (always 0); use the
  decode log `pre-allocated usage` or `kv_used_tokens - decode_sum_seq_lens`.
- Event-driven gauges: decode `decode_sum_seq_lens` / `kv_used_tokens` refresh only on decode batches (0 during
  warm-up); in one sweep every decode series had std 0 over 46,322 scrapes while the log showed 1.4-4.9 running (cause
  not established). Check std/min/max once per stack against log lines.
- `kv_used_tokens` is non-evictable usage; resident = used + evictable; ~100 % resident is not exhaustion (prefill
  non-evictable 7.44 % with resident 99.868 %; teammate code read, SGLang 0.5.19).
- `sglang:is_cuda_graph` sampled ~0 while mode-labelled counters showed 100 % graph decode (121,099 vs 0 passes);
  prefer monotonic counters (teammate).
- Idle-rank trap: an idle DP rank reports spec accept length 0.0; read under load, active ranks only.
- After `/flush_cache` the idle host-used gauge stays stale; verify reset via `Cache flushed successfully` per rank and
  GPU used/evictable = 0 (teammate).
- Hit counters: v0.5.22 changed server-side cache-hit counter semantics (log 48.1 % vs API `cached_tokens` 96.3 %,
  throughput equal; teammate); write_back makes client GPU+host hit exceed 100 %; AgentX gpu_hit 0.37-0.50 vs prefill
  log 0.963-0.966 (open); ATOM's reported prefill hit 94.4 % vs our server metric 63.7 % / 57.5 % (S1 / S2) is
  unexplained, definitions not shown to be the same (open).
  Recompute hits from per-request cached / prompt tokens.
- Denominators and metadata: mixed (aggregated) runs score total/4, PD total/8 (mixed 105,108 vs PD 146,569 total);
  `decode_dcp_size` reads 1 for DCP4; a PP4xTP1 prefill recorded as TP1 gave total/5. The best-stack JSON records
  `tp 8`, `prefill_tp 4`, `prefill_pp 1` for a PP4xTP1 prefill. `is_multinode: true` is inferred (wrong for
  same-node). Recompute per-chip from total and the real GPU count.
- AIPerf: per-request metrics are `{value, unit}` objects (reading them as floats silently matches nothing); aggregate
  `output_expected` mean (1708.02) vs `output_actual` (509.11) are differently defined (inflated a deficit > 10x);
  progress `errors=0` vs 39 raw error records (teammate); server-metric aggregation warned of counter resets and its
  GPU hit (0.828) disagreed with per-request records (teammate). `ignore_eos=true` still left ~3 % of requests short
  (actual/requested 96.45 %; teammate).
- Definitions (code read, InferenceX `918524ff` / aiperf): tok/s/chip = (sum ISL + sum actual OSL) / duration / GPUs,
  input includes cache-hit tokens; headline ITL = request-level p50; TPOT reuses ITL samples; interactivity = 1/ITL
  (so p90 < p50); error-adjusted percentiles append +inf per failed request.
- SGLang log lines are per DP rank; `server_args` prints `max_running_requests` twice (passed and DP-adjusted
  effective); use the effective one for occupancy (official source). Logs contain binary bytes: `strings | grep -a`.
- Decode log fields (code read, v0.5.21-based image): the decode stat line (per DP rank, every
  `decode_log_interval`=40 forwards) reports `#token` = pool - free - evictable and `pre-allocated usage` = KV reserved
  for in-flight transfers / `max_total_num_tokens`; running KV ~ token usage - pre-allocated usage. The prefill line has
  no host-pool usage field.
- AgentX accounting: `records_dropped_total` is not warm-up + error (the sets overlap; code read); one aggregator used a
  single rank's host capacity as the global one (teammate).
- Naming: run suffix `_triton` meant a launch-argument capture, not a backend A/B; name variants by the variable they
  change.
- Scrape gaps: record them (2.4-3.6 % timeouts under bursts), never zero-fill; compute rates from first/last cumulative
  counters over the fixed window.

## Sources

- Pack-ups: c32-c40 same-rail (2026-09-18) README + notes §9; c40 real-acceptance (2026-09-18) notes §2, §4, §7;
  t2-sweep sim-acc (2026-09-20) notes §3; p8d8 agentx sweep (2026-09-20) notes §6, ITL-inversion analysis §3;
  same-node triton/idxshare c40 (2026-09-23) config audit, RESULT; same-node p4d4 c40 (2026-09-22) RESULT;
  v0521-1p1d c44 (2026-10-12) working process R002, R024, RUNBOOK v2; v0521-cap-c44c48 (2026-10-13) notes §3,
  research R2; v0521-hicache-sensitivity (2026-10-14) notes §1-§2, research VERIFY; v0521-prefill-complete
  (2026-10-14) notes §3-§4; v0521-runshare-highconc (2026-10-14) README; v0521-offloaderv2 (2026-10-15);
  v0521-offloaderv2-burst-c56c64 (2026-10-19) notes §5, results.csv; v0521-baseline-xnode-g3g4 (2026-10-22) notes §1,
  summary.tsv; v0521-idxshare-maf-fix (2026-10-21) tokdiff script, ledger 10-20; dcp4-pd (2026-10-22) notes §14;
  teammate DCP S1-S3 (2026-10-22) notes §1; ppda-pp4-dpa4-kf and ppdc-pp4-dcp4 (2026-10-23) audit, census, gap
  analysis; llrepro-atomdyn-tune (2026-10-25) notes §1, §10, R2 code read; llrepro-ppcomm-c88 (2026-10-25);
  llrepro-k3-fp8-gemm-mem (2026-10-27) sites; llrepro-c104-tail (2026-10-28) README, sites, worker script;
  patch inventory (2026-10-27) config findings.
- Optimization ledger of the 4+4 campaign (2026-10-28) rows 4, 13, 14, 21, 22, 40, 45r, 51; debug ledger
  (2026-10-13..10-28) entries cited in the trace.
- Teammate notes: experiment summary (2026-10-08) dimension analysis; request matching (2026-09-23); output length,
  cache-reset validation, A0 findings; C144 runtime RCA (2026-09-22); session-affinity follow-up plan (2026-09-28);
  v0.5.22 mixed correctness (2026-10-19); cross-rank research (2026-09-22).
- Pack-up of the MTP garble root cause (2026-09-18): peer-kit env audit.
- Child handoff `warm-stack-protocol` summary.json.
