# Workload and concurrency (closed-loop AgentX)

## Purpose

What this node is: the overview of the workload side of PD-AgentX tuning. Before any engine lever, it pays to know
(1) what the score actually counts, (2) what the agentic workload looks like and how it drifts, and (3) at which client
concurrency to measure. This branch holds one child handoff (`concurrency-sweep`) and two method sub-items written
inline below (`score-anatomy`, `workload-characterization`).

Where it applies: any PD-disaggregated (prefill leg -> KV transfer -> decode leg) deployment benchmarked with a
**closed-loop, multi-turn, long-context agentic replay** (here: InferenceX AgentX, scenario `inferencex-agentx-mvp`,
public trace set `semianalysisai/cc-traces-weka-062126`, 393 traces, driven by AIPerf). Each of the CONC lanes replays a
session: it waits for its previous turn to finish (plus an idle gap) before sending the next one, so the request rate
is an output of the system, not an input.

Transferability: **[agnostic]**. The rules transfer to any model; the numbers (ISL, OSL, peak CONC) are GLM-5.2 on
MI355X with this trace set and must be re-measured.

Takeaway for a new model:
1. The score is ~99 % input tokens (cache hits included): tok/s/chip ~ qps x mean ISL. Any delta must be split into a
   rate part (qps) and a mix part (mean ISL); a "gain" that is only a lighter mix is not more capacity.
2. In the closed loop, lambda = CONC / (idle gap + TTFT + decode time). TTFT inflation lowers qps directly. On the
   v0.5.21 same-node runs TTFT was the term that moved (5-12 s) while TPOT stayed ~11-15 ms, so qps tracked TTFT there
   (cross-run correlation, not a controlled split); a teammate's 2P1D comparison (second-hand) shows the opposite trade
   is possible, so read the full lane cycle, not one latency.
3. The workload is long and heavy-tailed (ISL p50 72k-110k, p99 674k, max 755k) and drifts within one hour
   (ISL ~100-117k early -> 147-166k late), so the end of the run sets the capacity limit, not the average. The mix
   differs > 3 % run to run; warm-up requests are `max_tokens=1`.
4. Concurrency is the first-class knob and its peak moves after every capacity or step-time change (C40 -> C56 ->
   C72-C80 -> C96 -> C104 on GLM-5.2): re-sweep, bracket the peak, replicate (child `concurrency-sweep`).

## Tree position

- Parent handoff: `root` - PD-disaggregated AgentX throughput tuning knowledge tree (distilled from GLM-5.2 on MI355X,
  SGLang + Mooncake RDMA: 20.7k -> 48.2k tok/s/chip).
- Child handoffs: `concurrency-sweep` (Concurrency sweep; re-sweep after every stack change). It covers its own inline
  sub-item `saturation-signatures`.
- Sub-items covered inline (non-handoff descendants): `score-anatomy` (method), `workload-characterization` (method);
  see "Sub-items".
- Cross-links (edges in tree.final.json): this node has none of its own. Edges of the inline sub-items:
  `score-anatomy`: `measured-by -> judge-beyond-score`; `workload-characterization`: `related -> warm-stack-protocol`.
  Edges of the child: `concurrency-sweep`: `depends-on -> bottleneck-localization`; `saturation-signatures`:
  `related -> transfer-timeouts`.
- Incoming edges: `tuning-flow uses -> concurrency-sweep`; `case-v0519-start exercised -> concurrency-sweep`;
  `measurement-discipline related -> score-anatomy`; `judge-beyond-score related -> score-anatomy`.

## How to run

Decision guide (a suggested order on a new model, not a checklist to complete; commands in `items/command`). Skip
steps your evidence already answers; the checks in this kit are a minimum bar, and polishing trivia (extra columns,
re-deriving numbers you already have) is a waste of tokens and GPU hours.

Step 0 (before the costly steps 5-6, each CONC point is a 1 h+ run plus warm-up): do the cheap analysis in
`## Open directions` - read the scorer and replay code, check how published references define their headline, read
the qps / mean ISL / TTFT / time-bucketed decode and prefill counters of the runs you already have, and plug them into
the closed-loop model. Run a new CONC point only when it can discriminate named hypotheses (e.g. "the peak moved up"
vs "the gain is a lighter mix").

| Order | When | Part | What to do | Measured effect on GLM-5.2 |
|---|---|---|---|---|
| 1 | once, before tuning | `score-anatomy` | read the scorer code: which tokens count (cache hits?), which GPUs divide; recompute per-chip from total tok/s and the real P+D GPU count | input 20,561.9 of 20,711.1 tok/s/chip at C40 (99.3 %); per-chip = total / 8 GPUs (P4 + D4) |
| 2 | once, then per shape | `workload-characterization` | pull ISL/OSL histograms from a profiled run; time-bucket ISL, decode running, KV usage, prefill batch rate over the hour | ISL p50 72,380 / p99 674,062 (C80); ISL mean 104,941 (0-10 min) -> 166,027 (50-60 min) in one C96 run |
| 3 | every run, after the bench | `score-anatomy` | decompose the score delta into qps and mean ISL; read TTFT next to them | X1 +0.42 % = qps +3.1 % x ISL -2.5 %; llr2 score -3.7 % with qps +2.4 % (ISL -6.0 %) |
| 4 | after the first stable stack | `score-anatomy` (closed-loop model) | fit lambda = C/(g + TTFT + D) on 1-2 runs; read how many seconds of TTFT a CONC step can afford | model C40 22.6k vs actual 22.1k; at C44 each 1 s TTFT ~2.5 % of score (inference) |
| 5 | after a structural win or a large capacity / step-time change | child `concurrency-sweep` | sweep CONC from below the last peak, step 8 (4 near the knee), bracket, replicate the best point | peak C104 = 48,204 (mean of 3) vs C96 47,897 (+0.6 %); C112 -6.3 % |
| 6 | every run | `workload-characterization` (warm-up) | do not judge liveness or capacity from the warm-up phase (max_tokens=1, cold cache); arm watchdogs only after profiling starts | warm-up C40 ~18 min; C64 overload: warm-up alone 5,354 s |

Knobs (client side; exact names as used):

| Knob | Value on GLM-5.2 | Note |
|---|---|---|
| `--concurrency` (`CONC`) | 32 ... 256; best stacks 88-104 | number of trajectory lanes, not running batch |
| `--benchmark-duration` (`DURATION` / `AGENTX_DURATION`) | 3600 (full); 1200 (fast) | `DURATION>=900` keeps the submission valid |
| `--warmup-requests-per-lane` (`AGENTX_WARMUP_REQUESTS_PER_LANE`) | 10 (full); 1 (fast) | warm-up records are dropped (444 at C40) |
| `--trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75` | as run | where in each trace a lane starts |
| `--trace-idle-gap-cap-seconds 300` | as run | caps the replayed idle gap (the model's g ~16 s is derived as C/lambda - e2e latency, not measured directly) |
| `--warmup-grace-period 1800`, `--random-seed 42`, `--failed-request-threshold 0.10`, `--use-server-token-count`, `--num-dataset-entries 393` | as run | ISL counts cache-hit tokens (metric code read); the exact effect of `--use-server-token-count` was not code-read here |
| `AIPERF_EXPERIMENTAL_FAST=1` | not used | only sets duration 1200 + warm-up 1/lane (code read); config files set both explicitly |

Decision rule for the branch (guidance; the GLM-5.2 bands are priors): keep a change if its gain survives the qps x
ISL decomposition (qps up, or ISL-normalized rate up) and exceeds the replicate spread (+-1 % on the best stack);
re-find the CONC peak after a kept change. Comparing runs at different CONC, window length or warm-up protocol gives a
confounded delta (a measurement-correctness hazard), so match them. If two or three consecutive one-knob changes or CONC
steps land inside the noise band, step back: re-diagnose the binding stage and look at the structural options in
`## Open directions`, and keep some budget for exploratory runs.

## Result

Status of this node: **method** (overview). Evidence: mixed (experiments, code reads, a fitted model = inference,
teammate analyses = second-hand, labelled per row). Unit: AgentX total tok/s per GPU over all P+D GPUs
("tok/s/chip"), MTP with **simulated acceptance** (`SGLANG_SIMULATE_ACC_LEN` 3.61 at EAGLE 5/1/6, 2.99 at K3): timing
only, no correctness claim.

### Child handoff headline

| Child | Headline (GLM-5.2) | Reference | Delta | CONC | Shape | Status | Evidence |
|---|---|---|---|---|---|---|---|
| `concurrency-sweep` | C104 mean of 3 = 48,204 (48,713 / 48,103 / 47,795); llr37 = the best-stack run | C96 mean of 2 = 47,897 (llr35 / llr35r), same stack | +0.6 % (single run +1.7 %); C108 47,322, C112 45,668 (-6.3 % vs llr37) | 104 | 1P1D 4+4 cross-node: PP4xTP1 prefill -> TP4/DP4 DPA decode, EAGLE K3 (3/1/4), sim acceptance 2.99 | kept | experiment |
| `concurrency-sweep` (peak history) | peak C40 (v0.5.19 cross-node P4D4) -> C48 (v0.5.21 same-node) -> C56 (v0.5.21 cross-node, 25,524) -> C72-C80 (PP4 prefill + DCP4 decode, 31,128) -> C96 (4+4, 44,432) -> C104 (K3 stack, 48,204) | each stack's lower points | past the knee: -6.3 % (+8 lanes, best stack) to -25.9 % (+16 lanes, KV-capacity-bound v0.5.19 stack) | - | various | kept | experiment |
| `concurrency-sweep` (garble-free stack) | C88 44,245 (single run) | unsafe stack C104 48,204 | -8.2 %; peak moved down to <= C88 | 88 | same 4+4 with PP comm overlap off + decode custom AR off | open | experiment |

### Inline sub-item headlines

| Sub-item | Headline | Status | Evidence |
|---|---|---|---|
| `score-anatomy` | score ~99 % input: C40 20,561.9 of 20,711.1; e2g A2 21,957 of 22,114; score ~ qps x mean ISL (X1 +0.42 % = qps +3.1 % x ISL -2.5 %) | method | experiment + code-read |
| `score-anatomy` | closed-loop model lambda = C/(g + TTFT + D), g ~16 s; C40 model 22.6k vs 22.1k actual | method | inference (fitted on two runs) |
| `score-anatomy` | mean ISL falls with CONC: ppdc C56 130,322 -> C80 111,655 (-14.3 %) | info | experiment |
| `workload-characterization` | ISL p50 72,380 / p99 674,062 / max 754,580, 11.7 % above 256K (C80, 4,240 requests) | info | experiment |
| `workload-characterization` | in-run drift (llr24 C96): ISL mean ~100-117k (first 40 min) -> 146,963 / 166,027 (last 20 min); decode running ~66 -> ~36 with KV 0.92-0.94 | info | experiment |
| `workload-characterization` | warm-up requests are max_tokens=1 (code read); first wave of 48 cold turns 565-836 s (cause of the slow case open) | info / open | code-read + experiment |

Noise band and replicates: +-1 % score on 3 replicates of the best stack (qps +-0.1 % on 2); mean ISL differs 1-6 % per
run in the C80 series and 141-149k (about +-3 % of score by itself) in the v0.5.21 same-node series. Most other rows are
single runs.

## Environment

Placeholder environment (details in `items/env/environment.md`): 8-GPU MI355X (gfx950, 288 GiB HBM) nodes; 1P1D PD,
either both legs on one `<tuning-node>` (KV over HIP IPC/XGMI via Mooncake) or `<prefill-node> -> <decode-node>` over
Mooncake RDMA (one ionic NIC per GPU). Model GLM-5.2-MXFP4 (`${MODEL_DIR}`), fp8_e4m3 KV. Serving `${IMAGE}` =
SGLang-based ROCm image + local patches: sglang 0.5.19.dev20260917+ga9fb1c3238 (09-18..09-23), sglang
0.5.21.dev20261008+g11b1fb21de (10-08..10-21), a v0.5.22-based image (10-22..10-28). Client: InferenceX 918524ff AgentX
replay via AIPerf (0.12.0), trace set cc-traces-weka-062126 (393 traces), seed 42.

## Watch out

- **Simulated acceptance is not correctness.** All throughput numbers here use simulated MTP acceptance; the 48,204
  stack garbles with real acceptance, and OSL statistics under simulation describe the simulated draft (real-acceptance
  C40 OSL mean 472 vs ~1,000 in simulated runs).
- **Mix drift confounds every score.** Report qps, mean ISL, TTFT p50/p90 and TPOT with the score; deltas below ~1-2 %
  are noise without replicates.
- **ISL falls as CONC rises** (fewer long cold requests complete inside the window), so part of a higher-CONC score is a
  lighter mix.
- **Whole-run averages hide the late-run limit**: contexts grow through the hour; bucket the queue counters by time.
- **Warm-up is not the scored workload**: `max_tokens=1`, cold prefix cache, no decode batch lines; warm-up speed did not
  track the score; do not extrapolate warm-up time from the first wave (estimate was ~4x wrong).
- **Metric denominators**: per-chip must divide by all P+D GPUs; one kit's JSON metadata divided by 5 instead of 8 for a
  PP4xTP1 prefill + TP4 decode (see `judge-beyond-score` / `metric-semantics` under `measurement-discipline`). A
  published headline may be an input-only column.
- **Do not cap context length blindly**: `--context-length 262144` would reject 11.7 % of AgentX requests.
- Open: why the warm-up first wave was slow in one run (836 s vs 565-649 s); the cause of late-run growth beyond
  "longer later turns" is not established per run.

## Open directions

GLM-5.2 numbers here are priors, not rules. Not tried or not isolated around this node:
- Why ISL grows within a run and why decode running falls while KV stays full: the pack-up's reading, no per-run
  causal split. Why mean ISL falls with CONC is likewise not established per run.
- TTFT -> qps coupling is a cross-run correlation; the closed-loop model was fitted on two v0.5.21 same-node runs and
  no refit on the 4+4 / C104 stack is recorded. The teammate 2P1D comparison (second-hand) shows the opposite trade.
- Warm-up first-wave slowness (836 s vs 565-649 s) is open, one sample each; the next step named was capturing the
  `/metrics` prealloc / queue gauges during warm-up. The effect of `--use-server-token-count` was not code-read.
- The throughput identity (~0.7 req/s per prefill GPU ceiling) is second-hand, from API/PR data and an unofficial run.
- The garble-free stack peaked at <= C88 (44,245, single run, open): the peak depends on the correctness-safe config.
Could flip on another model / hardware (inference): the "~99 % input" anatomy needs long ISL, short OSL and ~96 %
prefix reuse; real acceptance changed OSL (472 vs ~1,000 simulated), so a workload with longer outputs, lower reuse or
real acceptance shifts weight to decode time D and TPOT. The CONC peak moved with every stack (C40 -> C104).
If re-sweeping CONC stalls inside the noise band, the limit is capacity, not the lane count: re-run
`bottleneck-localization`, then consider `shape-pd-ratio-instances` (prefill GPU share / instance count),
`decode-dpa-vs-dcp`, `prefill-pp4-tp1`, `decode-kv-capacity` (late-run decode KV ~0.92-0.94), `async-cpu-tier`,
`context-resend-decode-radix`.
Cheap analysis before a GPU sweep on a new model: read InferenceX `request_metrics.py` (total_tput, lines 213-241),
aiperf `agentic_replay.py` (`_WARMUP_MAX_TOKENS`), InferenceX `benchmark_lib.sh` (`AIPERF_EXPERIMENTAL_FAST`) and the
repo `collect_agentx.py` with LSP/serena; check how references publish (Infera PR #209 (ATOM recipe analysis, second-hand) headline = input-only column, PR
#4045 body = total; gh search the scorer repos for metric changes); read qps, `tokens.input.mean`, TTFT p50/p90, the
time-bucketed ISL (`items/code/isl_series.py`) and decode running / KV usage / prealloc / prefill batch rate from the
server logs (child `concurrency-sweep`, `bneck_prealloc.py`) of the runs you already have.
If the closed-loop model, refit on your runs, says the extra TTFT of the next CONC step eats its lane gain, or the
stage counters show a saturated stage, that CONC point is unnecessary (inference); if no stage is saturated at the
current peak, a sweep is the decisive experiment.

## Sub-items

### score-anatomy - Score anatomy: tok/s/chip ~ qps x mean ISL; closed-loop lambda = C/(gap+TTFT+decode) (method)

[agnostic] Edge: `measured-by -> judge-beyond-score`.

**Metric definition (code read).** InferenceX `request_metrics.py:213-241`: total_tput = (sum of input_sequence_length
including cache-hit tokens + sum of output tokens) / (last end - first start), divided by prefill + decode GPUs. Our
collector computes the same (check: 1,272,944 / 20 = 63,647). The repo collector (`collect_agentx.py`) divides total
tokens/s by prefill + decode GPUs, checks it equals the aggregate `per_gpu` value and skips points whose replay exited
with an error. A published "48.2K" headline (Infera PR #209 (ATOM recipe analysis, second-hand)) is the input-only column; another PR body reports the total.
Windows differ between publishers (3600 s vs 1800 s).

**Composition (experiment).**

| Run | Total tok/s/chip | Input | Output | Date |
|---|---|---|---|---|
| C32 (1200 s, fast) | 12,448.1 | 12,358.5 | 89.6 | 2026-09-18 |
| C40 (3600 s, full, sim acceptance) | 20,711.1 | 20,561.9 | 149.1 | 2026-09-18 |
| C40 real acceptance | 12,157 | 12,102 | 55.2 | 2026-09-18 |
| e2g A2 (v0.5.21 same-node C40, warm second run) | 22,114 | 21,957 | - | 2026-10-12 |
| hc50 A2 (aggregate tok/s, not per chip) | - | 159,721 | 1,176 | 2026-10-12 |

The C32 and C40 points differ in six settings (not a controlled pair). Theoretical prefix-cache hit of the trace:
0.961-0.9615 (C40), 96.45 % (P8D8 C80). How cached input tokens should weigh the score is an interpretation (inference).

**Decompose every delta into qps x mean ISL (experiment).**

| Comparison | Score | qps | Mean ISL | Reading |
|---|---|---|---|---|
| X1 (C44) vs e2j R2 (C40), same-node v0.5.21 | +0.42 % | +3.1 % | -2.5 % | rate gain eaten by a lighter mix |
| q1 C52 vs C48 | -4.0 % | +3 % | -6.7 % | lighter mix, score down |
| tb56 A2 vs tb56n | - | +1.2 % | -3.4 % | mix confound |
| llr2 (decode mem 0.95) vs llr1, 4+4 C80 | -3.7 % (35,997 vs 37,392) | +2.4 % (2.619 vs 2.557) | -6.0 % (109,075 vs 116,043) | TTFT p90 6.51 vs 10.14 s: a better point hidden by the mix |
| teammate warm-up round vs scored round (second-hand) | -13.6 % (24,958 vs 28,900) | equal | -14.3 % (105.1k vs 122.6k) | entirely mix |

**Closed-loop throughput model (inference; calibrated on e2g A2 and X1, 2026-10-12).**
lambda = C / (g + TTFT + D); g ~16 s idle gap per request (from lambda x e2e: 16.3 s e2g A2, 15.8 s X1); D = OSL x TPOT,
OSL ~1,000; TPOT = (26 + 2.9 x 1.5 x R/4) / 3.61 ms with R = lambda x D (node running); score = lambda x 148k / 8.
Calibration: C40 at TTFT 5.3 s -> 22.6k model vs 22.1k actual (+2 %); C44 at TTFT 9.0 s -> ~21.7k at X1's ISL vs 21,773
actual; C48 actual 22,306 at TTFT 11.97 s vs the 12 s column 22.5k.

| CONC | TTFT 5.3 s | 7 s | 9 s | 12 s |
|---|---|---|---|---|
| 40 | 22.6k | 21.7k | 20.6k | 19.2k |
| 44 | 24.5k | 23.5k | 22.4k | 20.9k |
| 48 | 26.2k | 25.2k | 24.1k | 22.5k |

Use: it tells how many seconds of TTFT a CONC step can afford (C40 -> C44 raised TTFT 5.3 -> 9.0 s, +70 % for +10 %
lanes; the planning note concluded, as an inference from the model, that C48 was worth running only after the KV-send
path was improved; the later q1 stack (planned as KV-send fix + prefill mem 0.88 + decode max_running 96) peaked at C48, 22,306, single
run).

**TTFT coupling (experiment, correlations across runs).** C44 raised qps only +0.4..+2 % while TTFT grew ~+3 s and ISL
fell ~3.5 %; runshare v1 TTFT +0.9 s gave qps -1.8 %; a bigger prefill KV pool cut TTFT 12 -> 5-6 s and raised qps
1.22 -> 1.41. TPOT stayed ~11-15 ms across these. Second-hand (teammate, 2P1D v0.5.22 vs a run on another cluster):
equal req/s (4.38 / 4.35) and equal per-request latency (29.1 / 29.8 s), but decode 23.1 vs 18.8 s and pre-first-token
6.0 vs 11.0 s; the teammate's reading (not verified here) is that slower decode keeps more sessions in decode and fewer
queue at prefill, so low TTFT and high ITL can be one equilibrium. Compare lane-cycle splits, not single latency metrics.

**Mean ISL falls as CONC rises (experiment).** ppdc (PP4 prefill + DCP4 decode, 2026-10-23): C56 130,322 / C64 124,781 /
C72 119,069 / C80 111,655 (-14.3 % C56 -> C80) while qps rose 1.671 -> 2.208.

**Throughput identity and lane metrics (second-hand, teammate analyses; inference from public/PR data).**
tok/s/GPU ~ prefill GPU fraction x req/s per prefill GPU x tokens/request:

| Point | Prefill fraction | req/s per prefill GPU | tokens/request | Estimate | Measured |
|---|---|---|---|---|---|
| GB300 Dynamo 3P1D C264 | 0.60 | 0.77 | 140k | 64.7k | 63.6k |
| ATOM 1P1D C96 | 0.50 | 0.73 | 117k | 42.7k | 42.9k |
| teammate 2P1D C176 | 0.50 | 0.55 | 130k | 35.8k | 35.6k |
| teammate 1P1D C88 | 0.33 | 0.69 | 120k | 27.3k | 27.5k |

The teammate analysis reads the per-prefill-GPU ceiling as about 0.7 req/s on all three stacks (0.69-0.77 at the
saturated points; the 2P1D C176 point ran at 0.55, below it) and concludes the per-GPU winner is the stack that needs fewer decode GPUs to hold the target interactivity.
Lane metrics (`lane_metrics.py`): 4+4 C80 = 20 lanes per decode GPU, 623 output tok/s per decode GPU, decode step 71-78 ms
(log); ATOM C96 = 24 lanes, 775 tok/s, step ~59 ms (estimated as ITL x 2.99). Express results per decode GPU to compare
stacks with different P:D splits.

### workload-characterization - Characterize the agentic workload: ISL tail, in-run drift, warm-up, mix variance (method)

[agnostic] Edge: `related -> warm-stack-protocol`.

**ISL / OSL profile (experiment; all AgentX cc-traces-weka-062126).**

| Run (date) | Requests | ISL mean | ISL p50 | ISL p90 / p95 / p99 | OSL mean / p50 | Note |
|---|---|---|---|---|---|---|
| C40 real acceptance (2026-09-18) | 1,151 | 116,963 | 89,489 | 204,259 / 322,090 / - | 472 / 265 | real MTP acceptance |
| t2f P4D4 C40, sim (2026-09-19) | - | 141,801 | 109,260 | - / 330,682 / - | 1,041 / 402 (expected 1,325) | sim 3.61 |
| P8D8 C80, sim (2026-09-20) | - | 118,523 | 74,210 | - | - | theoretical hit 96.45 % |
| same-node v0.5.19 C40 (2026-09-23 pack-up) | - | 145,279 | 110,498 | 275,315 / 337,078 / - | 987 / 390 (p90 2,345) | decode running per DP rank p50 4, p90 6, max 15; context per running request p50 ~237K |
| teammate-kit S2 C80 (2026-10-22) | 4,240 | - | 72,380 | - / - / 674,062 (max 754,580) | - | share > 128K 29.0 %, > 192K 18.1 %, > 256K 11.7 %, > 384K 6.3 %, > 512K 3.3 % |

Consequences: long-ISL, short-OSL, small decode batch per rank (p50 4 per DP rank at C40); input dominates the score;
`--context-length 262144` (to shrink graph page tables) would reject 11.7 % of requests (rejected).

**In-run drift (experiment).** llr24 (4+4, EAGLE 5/1/6, C96, 2026-10-26), 10-min buckets:

| Minute | Requests | ISL mean | ISL p90 | OSL mean |
|---|---|---|---|---|
| 0 | 1,640 | 104,941 | 217,804 | 1,005 |
| 10 | 1,853 | 116,774 | 262,618 | 983 |
| 20 | 2,108 | 106,633 | 260,834 | 957 |
| 30 | 2,181 | 99,074 | 207,876 | 898 |
| 40 | 1,545 | 146,963 | 287,208 | 1,182 |
| 50 | 1,338 | 166,027 | 325,807 | 1,103 |

Decode running (sum of 4 ranks) peaks ~66 at 20-40 min and falls to ~36 while decode KV usage stays 0.92-0.94; prefill
PP0 batches/s falls ~2.3 -> ~1.45 in the last 20 min. Same pattern in llr7 (C80, 5-min buckets): decode running 48.7 ->
54.2 -> 33.2, transfer 20.3 -> 25.0, usage mean 0.86 -> 0.91 (max rank 0.96), prefill PP0 batches/s 2.15 -> 1.20, queue
4.8 -> 5.8, pending tokens up to 1,119k; llr23 (C88) prealloc sum 0.2 -> 8.5. Mechanism as written in the pack-up:
later turns are longer, so fewer requests fit the fixed KV pool; a per-run causal split was not measured.

**Mix variance between runs (experiment).** llr1 vs llr2 mean ISL 116.0k vs 109.1k; llr3..llr7 116.4k -> 120.6k;
steady-window ISL differed 3.5 % between llr7 and its replicate; v0.5.21 same-node runs 141-149k. Summary rows therefore
carry score, qps, ISL mean, TTFT p50/p90, TPOT, KV transfer p50/p90, prefill queue, decode transferred time, GPU/CPU
prefix hit.

**Warm-up semantics (code read + experiment).**

| Fact | Value | Evidence |
|---|---|---|
| Warm-up requests | `_WARMUP_MAX_TOKENS = 1` (aiperf `agentic_replay.py:86`) on every warm-up request: no decode batch lines; decode lines start ~10 s into profiling | code-read + experiment |
| Watchdog trap | a guard that stopped the bench when decode stopped batching killed one run in warm-up; v2 arms only after profiling starts | experiment |
| Retracted claim | "tokenizer/detokenizer 4/4 workers drop decode log lines" was wrong (warm-up has no decode steps) | experiment |
| Warm-up duration | C32 ~10 min (1/lane), C40 ~18 min (10/lane, 444 records dropped), P8D8 C80 27 min, C64 overloaded (wts64) 5,354 s for 707 requests | experiment |
| Extrapolation trap | first 84 cold requests projected 1-2 h / ~9 h; measured C80 warm-up ramped ~7/min -> ~115/min, 27 min (~4x wrong) | experiment |
| Apparent stall | C32 `returned=0/66` at 90 s (prefill saturated, ~1.5 M pending tokens per rank) drained to 59/66, errors 0, at 570 s; C40 `sent=44` plateau = first-wave barrier (44 in-flight lanes at CONC 40 is the harness convention); prefill `/health` curl timeouts while batches advance = saturation | experiment |
| First wave | 48 cold first turns gate prefix reuse (first hit ~10 min); first-wave time e2b4 836 s vs e2c 649 / c44d 595 / e1c 565 s; first-wave prefill 10.5k vs 14.0-15.4k tok/s with prefill idle 350-450 s per rank; dispatch and DP split ruled out; decode admission undecidable from logs | open |
| Warm-up vs score | warm-up speed did not track the score (e2d slow warm-up, 21,383) | experiment |
| Fast vs full | `AIPERF_EXPERIMENTAL_FAST=1` only sets duration 1200 + warm-up 1/lane (InferenceX `benchmark_lib.sh:1979`); `DURATION=` on the command line overrides the config | code-read |

## Mechanism (evidenced)

- Score ~ qps x mean ISL is arithmetic on the metric definition (code read), not a mechanism.
- Closed-loop rate depends on TTFT + decode time + idle gap: definition of the closed loop; the fitted coefficients are
  an inference calibrated on two runs.
- Within-run growth of ISL is measured (time-bucketed request log); that it causes the shrinking decode batch is the
  pack-up's reading (KV usage stays full while running falls), not a controlled experiment.

## Sources

- pack-ups 1p1d-samerail-c32-c40 and agentx-c40-realacc (2026-09-18): results README, workload distribution summary,
  benchmark command, notes sections 5-6.
- pack-ups agentx-t2sweep-simacc and p8d8 agentx-sweep (2026-09-20): t2f agentx json, ITL-inversion analysis section 7.2,
  notes section 7, REPRODUCE section 7.
- decode-side prefill-shapes analysis (2026-10-08), section 2.
- pack-ups samenode-v0521 agentx-c44 (2026-10-10, poll log, first-wave analysis), v0521-cap-c44c48 (2026-10-13, R2/R3
  research notes section 3), v0521-hicache-sensitivity, v0521-prefill-kv-bottleneck, v0521-runshare-highconc,
  v0521-c48-followups (2026-10-14/15).
- pack-ups dcp4-decode-gmu (2026-10-23, workload check), dcpx-xnode-dcp4decode (2026-10-22), ppdc-pp4-dcp4 (2026-10-23,
  summary.tsv), llrepro-pp4-dpa4 / kf-ar-topk / atomdyn-tune / ppcomm-c88 / c96-bottleneck (2026-10-24..26).
- ATOM/Dynamo vs SGLang analysis (2026-10-23), section 1 (InferenceX metric code read).
- teammate analyses (second-hand): GB300/ATOM PD throughput identity, Infera PR #209 (ATOM recipe analysis, second-hand) lane comparison, 2P1D v0.5.22 TTFT
  analysis, 2P1D warm-up round result.
- repo bench tools: collect_agentx.py, plot_agentx.py; weekly report 2026-10-19..26.
