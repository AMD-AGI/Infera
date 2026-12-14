# Real vs simulated acceptance; measuring acceptance

## Purpose

What this node is: the measurement method for speculative-decoding acceptance (EAGLE on a NextN / MTP draft layer)
in a PD-disaggregated deployment, and the line between the two ways acceptance enters a throughput campaign:

- **simulated** (`SGLANG_SIMULATE_ACC_LEN`): the engine forces the number of accepted tokens per verify step, so a
  sweep holds speculative behaviour constant and measures one other variable. Timing only: output is garbage by
  design and the acceptance gauge echoes the forced value. Every GLM-5.2 throughput number (20.7k -> 48.2k
  tok/s/chip) used it (3.61 at K5 = EAGLE 5/1/6, 2.99 at K3 = EAGLE 3/1/4).
- **real** (variable absent): the only mode in which output is correct and acceptance is information.

Transferability: **[arch:MTP]** (any model served with a speculative draft; the gauge, harness and PD-wiring points
are SGLang-specific, the method is not).

Takeaway for a new model: before choosing a simulated acceptance value or a draft depth K, measure real acceptance
offline on one colocated server, per request (completion tokens / verify steps), on two request sets: what the
benchmark client really sends, and real prompts. On GLM-5.2 these differed a lot (K5 2.67-2.81 on AgentX-like
synthetic prompts vs 3.81-3.92 on real coding prompts; simulated 3.61), and acceptance moved 1.78x on one unchanged
service with the prompt class alone. Treat simulated runs as timing runs (label them, never read their gauge), prove a
run is real by the variable's absence from the launch line, read live gauges only on DP ranks whose value moved,
never confuse accept length with accept rate (the two real AgentX PD readings, 2.57-2.59, were taken with the prefill
lacking the EAGLE args, see prefill-mtp-seed, so they are not a clean measure of the model's acceptance), and use real acceptance as a cheap PD wiring check (draft KV must reach
decode: give the prefill leg the same speculative args).

## Tree position

- Parent handoff: `spec-decoding` - Speculative decoding (EAGLE / NextN MTP).
- Ancestors: `root` - PD-disaggregated AgentX throughput tuning knowledge tree.
- Child handoffs: none (leaf handoff).
- Sub-items covered inline: none listed in the tree; this handoff covers five method parts as subsections of
  "How to run" and "Sub-items" (simulation semantics, offline measurement, live gauge reading, input dependence,
  PD wiring check).
- Cross-links (edges from tree.final.json): `related -> sim-acceptance-waiver` (simulated acceptance waives
  correctness: garbled-by-design output, the "forced < real so conservative" fallacy, the torn-down healthy run).
- Incoming edges (other nodes pointing here): `mtp-depth` -> `validated-by:acceptance-measurement` (the draft-depth
  K choice should be validated with the real K-ratio measured here); `sim-acceptance-waiver` -> `related`.

## How to run

Knobs (exact names as used; `items/command` shows them with placeholders):

| knob | where | values / meaning |
|---|---|---|
| `SGLANG_SIMULATE_ACC_LEN` | decode container env | 3.61 (K5), 2.99 (K3); absent = real acceptance |
| `SGLANG_SIMULATE_ACC_METHOD` | decode env | `match-expected`: each verify step draws floor or ceil of the value with weights that match the mean |
| `SGLANG_SIMULATE_ACC_TOKEN_MODE` | decode env | `real-draft-token`: forced-accepted positions take the draft's tokens, bonus from the target |
| `DECODE_SIMULATE_ACC_LEN` | bench harness | default `${DECODE_SIMULATE_ACC_LEN-3.61}` (single dash): pass it EMPTY for a real run |
| `--speculative-algorithm EAGLE --speculative-num-steps K --speculative-eagle-topk 1 --speculative-num-draft-tokens K+1` | decode AND prefill legs in PD | K = 5 or 3 on GLM-5.2 |
| `return_spec_tokens_details: true` | request body | returns `spec_verify_ct` and `spec_correct_drafts_histogram` per request |
| `sglang:spec_accept_length`, `sglang:spec_accept_rate`, `sglang:spec_verify_calls_total` | decode `/metrics`, per `dp_rank` | gauges (recent mean) and a counter |
| `accept len: X, accept rate: Y` | decode log `Decode batch` line | per-batch second source |

Procedure (suggested order; adapt it to what the campaign needs - the steps are a guide, not a checklist to
complete for its own sake):

0. **Cheap analysis before any GPU run** (see `## Open directions`, last bullet): read the launch line and the
   harness expansion of the simulation variable, the simulation code path, and existing decode logs / `/metrics`.
   Often this already answers the question (e.g. the run was simulated, so its gauge carries no information).
1. **Offline real acceptance first** (`items/command offline`). One colocated server (GLM-5.2: TP4/DP4 DPA, 4 GPUs),
   no simulation, conservative flags that are known to give coherent output (GLM-5.2: `--disable-custom-all-reduce`,
   no fused qk-norm-rope / aiter AR fusion, bf16 draft). Build two request sets: `code/acc_build.py` (40 requests that
   mimic what the AgentX/AIPerf client sends: trace-shaped messages, filler content, `ignore_eos`) and
   `code/acc_build_real.py` (16 real coding requests). Send each set greedy and sampled at 8-way concurrency to the
   same server at every K you consider (`code/acc_bench.py`), then `code/acc_analyze.py`: pooled accept length
   (tokens / verify steps), per-request p10/p50/p90, and the step-wise conditional acceptance curve. Read the output
   text: acceptance from a garbled server is not a measurement.
2. **Choose the simulated value consciously**. If the campaign must use simulated acceptance (comparability with a
   published recipe, or a correctness bug still open), write down the real values from step 1 next to it, and which
   direction the simulation biases the score on your workload.
3. **Correctness probe on the exact serving config, real acceptance**, before trusting a stack (temperature-0 probes:
   a simple question and an exact-echo nonce; GLM-5.2 also used GSM8K). Prove "real" with
   `items/command prove <launch-command-lines>` (0 occurrences of `SGLANG_SIMULATE_ACC_LEN`).
4. **Live gauge on the PD decode leg** (`items/command live`): scrape `/metrics` before the load, start the
   benchmark, scrape again while it runs, keep only ranks whose gauge is non-zero and changed
   (`code/accept_gauge_read.py`); cross-check with the decode-log `accept len` lines; optionally keep a time series
   (`code/mtp_sampler.sh`).
5. **If two acceptance numbers disagree**, run the single-variable input experiment on one live service
   (`code/acc_by_input.sh`: five prompt classes, same max_tokens and concurrency) before suspecting configuration;
   then tabulate every config row with first-hand evidence and mark rows confounded with the workload.
6. **PD wiring check** (`items/command wiring`): with MTP args on both legs, the real accept length on a standard eval
   must match a colocated server's on the same eval; a large drop means draft KV / draft index state is not
   transferred.
7. **When simulated runs choose K**, re-check the decision against the real K-ratio from step 1.

Decision rules (guidance; the correctness point is the one that protects results):
- A real-acceptance correctness probe passes on the exact config (coherent text AND min accept length over active
  ranks >= a bar; GLM-5.2 used 2.0 at K5) -> the stack can be benchmarked with simulation; otherwise fix first or
  state the waiver explicitly (the GLM-5.2 perf phase waived it by user decision; see `sim-acceptance-waiver`).
- When reporting an acceptance number, say which metric (length or rate) and whether it is real or simulated; workload
  / prompt set, greedy or sampled and active-rank count help a reader but are context, not a gate. Steps 5-7 are only
  worth their cost when the question they answer is open; polishing labels and tables beyond that is a waste.

## Result

Evidence: experiment unless stated. All acceptance values are accept LENGTH (tokens per verify step) unless marked
rate. Single measurements unless stated; no replicate was run for any acceptance cell.

### A. Real acceptance by workload (K5 = EAGLE 5/1/6 unless stated)

| date | label | workload | value | reference | delta | status | evidence |
|---|---|---|---|---|---|---|---|
| 2026-09-18 | realacc C40 (first real-acceptance AgentX run, P4D4 cross-node, decode custom AR off, prefill WITHOUT EAGLE args = mode N, draft KV not seeded) | AgentX C40, 1200 s | per rank 2.1500 / 2.3305 / 3.0750 / 2.7917, min 2.15, mean 2.5868 (4/4 ranks moved); rate 0.23 / 0.27 / 0.42 / 0.36 | simulated 3.61 | mean -28.3 % | PASS on bar >= 2.0; likely understates acceptance (mode N); a paired mode-N vs prefill-MTP measurement was not run | experiment |
| 2026-09-18 | same run, decode log | rows with >= 8 running requests | median 2.62 (n = 27 rows) | - | - | info | re-read of the run's log for this handoff |
| 2026-09-18 | real AgentX C72 P8D8 (another session; prefill speculative args not recorded) | AgentX C72 | mean 2.57 (2.05-3.26) | P4D4 C40 mean 2.59 (2.5868; the config-diff source rounds it to ~2.57) | ~0 | info: shape TP8 vs TP4 did not move it | experiment (first-hand server args) |
| 2026-09-18 | P8D8 probe, same service, only prompt class varies (max_tokens 512, 8-way) | memorized / codeedit / adversarial / boilerplate / freeform | 4.456 / 3.569 / 3.263 / 3.188 / 2.506 (rate 0.691 ... 0.301) | freeform 2.506 | +77.8 % (1.78x) | info | experiment |
| 2026-09-18 | P8D8 probe, first-ten-primes prompt, 16x temperature 0 | memorized | mean 4.69 (4.31-4.88) at max_tokens 2048; ~4.05 at 256 | - | - | info: easiest possible case, not representative | experiment |
| 2026-09-18 | R05 / R06 (root-cause rounds, custom AR off, NextN fusion fix in / out) | 8 short probes | 2.89 / 3.05 / 2.87 / 2.86 vs 2.80 / 2.81 / 2.55 / 2.63 | - | - | neutral (one sample each, overlapping log series) | experiment |
| 2026-10-26 | offline K5, bf16 draft | 40 AgentX-like synthetic | 2.806 greedy / 2.667 sampled | simulated 3.61 | -22.3 % / -26.1 % | info | experiment |
| 2026-10-26 | offline K3, bf16 draft | 40 AgentX-like synthetic | 2.605 greedy / 2.317 sampled | simulated 2.99 | -12.9 % / -22.5 % | info | experiment |
| 2026-10-26 | offline K5, bf16 draft | 16 real coding prompts | 3.920 greedy / 3.812 sampled | simulated 3.61 | +8.6 % / +5.6 % | info | experiment |
| 2026-10-26 | offline K3, bf16 draft | 16 real coding prompts | 3.242 greedy / 3.124 sampled | simulated 2.99 | +8.4 % / +4.5 % | info | experiment |
| 2026-10-26 | offline K5 (ledger entry) | 12 short generic prompts, greedy | bf16 draft 3.547 / 3.550; MXFP4 draft 3.16-3.42 | - | - | info (MXFP4 draft: 6.92 -> 5.07 GB) | experiment (ledger) |

Step-wise conditional acceptance P(draft i ok | draft i-1 ok), greedy: K5 AgentX-like 0.73 0.63 0.63 0.66 0.67;
K5 real 0.86 0.81 0.80 0.79 0.80; K3 AgentX-like 0.76 0.68 0.65; K3 real 0.88 0.84 0.83. Full table:
`items/result/offline_acceptance.md`.

Real K3/K5 accept-length ratio (arithmetic on the table): AgentX-like 0.928 greedy / 0.869 sampled, real prompts
0.827 / 0.820; simulated 2.99 / 3.61 = 0.828. The K3 adoption (llr27 = K3 stack run, 46,565 tok/s/chip, +4.8 % vs
llr24 = K5 stack run at C96) was measured with the two simulated values; real-acceptance e2e throughput was not
measured.

### B. Simulated runs: what the gauge shows (forced 3.61, K5)

| date | run | per-rank `spec_accept_length` | rate | note |
|---|---|---|---|---|
| 2026-09-22 | same-node P4D4 C40 | 3.725 / 3.575 / 3.450 / 3.625 (mean 3.59) | 0.49-0.545 | all four ranks moved; smoke reply `1!Sans!Sans!...` |
| 2026-09-23 | same-node C40, triton DSA + index_share | 3.575 / 3.500 / 3.525 / 3.650 (mean 3.5625) | - | all four moved |
| 2026-10-14 | ofs0 (a v0.5.21 OffloaderV2 round) | 3.551 / 3.539 / 3.675 / 3.55 | 0.508-0.535 | after-bench scrape |
| 2026-10-23 | ppda1 (PP4 prefill + DPA4 decode, C80) | 3.47 / 3.43 / 3.53 / 3.70 | 0.49-0.54 | after-bench |
| 2026-10-23 | ppda2 (ppda1 + a kernel team's decode kernels) | 3.58 / 3.68 / 3.60 / 3.66 | 0.515-0.535 | after-bench |

These readings echo the forced value; they carry no correctness or acceptance information.

### C. Broken path that simulation hid (real acceptance, K5, P4D4)

| round | decode custom AR | AITER AR fusion | per-rank length | coherent | verdict |
|---|---|---|---|---|---|
| R03 | on | on | 1.00 / 1.00 / 2.81 / 1.00 | 0/16 | FAIL |
| R04 (MTP off) | on | on | n/a | 16/16 | PASS |
| R07 | on | off | 2.51 / 3.65 / 1.00 / 1.00 | 0/16 | FAIL |
| R05 | off | on | 2.89 / 3.05 / 2.87 / 2.86 | 8/8 | PASS |
| R06 (NextN fusion fix out) | off | on | 2.80 / 2.81 / 2.55 / 2.63 | 8/8 | PASS |

Decode log of the broken config: `accept len 1.25 / accept rate 0.05`. Scope: TP4/DP4 with
`index_share_for_mtp_iteration=false` (a non-default override; the model config defaults it to true, and TP4 with it on
was never correctness-tested); a TP8/DP8 service with index_share at its default (on) and custom AR on read coherent 16/16 at
4.69 (two variables differ). Every simulated perf run with custom AR on looked healthy.

### D. PD wiring check (second-hand, a teammate's runs, GSM8K 1,319 questions, 64-way, real acceptance)

| prefill leg | decode | median accept len (decode log) | mean | GSM8K strict / flexible |
|---|---|---|---|---|
| no MTP args ("correct-v2") | - | 3.86 | 4.18 | - |
| PP4, MTP args, no HiCache | TP8 DPA | 4.55 (all GSM8K rows); 4.40 on rows with >= 8 running | 4.82 | 0.9674 / 0.9682 |
| PP4, MTP args, HiCache | DPA | 4.54 | 4.81 | 0.9719 / 0.9712 |
| TP4/DPA, MTP args | DPA | 4.60 | 4.93 | 0.9704 / 0.9697 |
| PP4, MTP args | DCP4 | 4.62 (rows with >= 8 running) | - | 0.9689 / 0.9704 |
| PP4, MTP args, HiCache | DCP4 | 4.50 | - | 0.9682 / 0.9682 |

Without prefill MTP args a long-context retrieval check read 1.6-2.1. +17.9 % median (3.86 -> 4.55) when the prefill
leg carried the MTP args.

### E. Real vs simulated e2e (not attributable)

| | realacc C40 (real) | simulated full C40 |
|---|---|---|
| tok/s/chip | 12,157 | 20,711 |
| TTFT p50 / p90 / p95 | 8.73 / 56.20 / 101.84 s | 3.97 / 14.11 / 24.66 s |
| ITL mean | 16.4 ms | 12.8 ms |

Differences besides acceptance: decode custom AR (off vs on), HiCache (off vs on), max-running / graph bs (64 vs
128), duration (1200 s fast mode vs 3600 s), warm-up. The real run also produced only 543,225 of 919,893 requested
output tokens (40.95 % deficit, 183 of 1,067 requests short; cause undetermined, the `DECODE_MTP=0` control was not
run). Status: info only.

Noise: no acceptance cell was replicated. Per-rank spread within one run was 2.15-3.08 (real, AgentX C40) and
3.43-3.725 (simulated). Gauge values are recent means and depend on when they were scraped.

## Environment

See `items/env/environment.md`. Summary: 8-GPU MI355X servers; PD runs P4D4 / P8D8 cross-node (`<prefill-node>` ->
`<decode-node>`) or same-node on one `<tuning-node>`; offline measurement on one 4-GPU colocated server. GLM-5.2 MXFP4
with its NextN layer as the EAGLE draft (topk 1), fp8 KV. Serving software: SGLang 0.5.19.dev20260917+ga9fb1c3238,
0.5.21.dev20261008+g11b1fb21de and v0.5.22-based `${IMAGE}` (SGLang + local patches), Mooncake transfer engine.
Workload: InferenceX AgentX agentic-coding replay (cc-traces-weka-062126) via AIPerf.

## Watch out

Full list in `items/watchout`. The main traps:

- Simulated acceptance is timing-only: forced accept count, unverified draft tokens in the output, gauge echoes the
  forced value. It hid a real garbling bug (decode custom AR). Do not gate simulated runs on coherence probes (a
  healthy 4.6 h run was torn down that way); do gate real runs.
- Prove "real" by absence of `SGLANG_SIMULATE_ACC_LEN` in the emitted launch line; `${VAR-x}` vs `${VAR:-x}` decides it.
- Accept length (accepted + bonus per step) is not accept rate (accepted / proposed); 1.25 vs 0.05 on one config.
- Idle gauge: 0.0 on ranks that never served, stale last value on ranks gone idle. Use only ranks that moved.
- Acceptance is input-driven (1.78x on one service) and the benchmark's synthetic filler can depress it; simulated
  3.61 flattered the AgentX stack (real mean 2.59) but under-states real coding prompts (3.81-3.92).
- The K3-over-K5 choice rests on the simulated pair; real K-ratios differ (0.87-0.93 AgentX-like vs 0.828 simulated).
- Real-vs-simulated e2e pairs on GLM-5.2 changed several variables at once; nothing is attributable from them.
- PD: speculative args on BOTH legs; otherwise draft KV is missing on decode (second-hand; silent on the SGLang
  version used, newer versions raise "state component count mismatch").
- Open: whether the AgentX-like filler or real prompts better represent production acceptance; real-acceptance
  throughput of the best stack (a teammate reports, second-hand, that it garbles with real acceptance with all its
  throughput flags on, mainly PP comm overlap and decode custom AR; see `sim-acceptance-waiver`).

## Open directions

GLM-5.2 numbers here are priors, not rules.

- Not tried / not isolated: no acceptance cell replicated; real-acceptance e2e throughput of the best stack never
  measured (K3-over-K5 +4.8 % rests on the simulated pair); no paired AgentX run with vs without prefill EAGLE args;
  realacc C40 41 % output-token deficit unexplained (`DECODE_MTP=0` control not run); index_share and custom AR
  confounded with the workload; R06 neutral on one sample; "high accept length with a degenerate shared tail" untested;
  which prompt set represents production is open.
- Could flip on another model / hardware (inference): acceptance is input-driven (1.78x on one service) and draft-
  dependent (MXFP4 draft 3.16-3.42 vs bf16 3.55), so a stronger draft or a benchmark without synthetic filler can put
  real acceptance above the simulated value (as real coding prompts did here, +4-9 %) and change the K-ratio that
  decided K3; newer SGLang raises "state component count mismatch" when prefill lacks the speculative args, so the
  silent PD wiring failure may not reproduce there.
- If the speculative lever stalls (K, draft precision, index sharing in the noise band): re-diagnose with
  `decode-step-anatomy` (verify was <= 42.3 of a 50.9 ms step) and `bottleneck-localization`, then consider the decode
  layout (`decode-dpa-vs-dcp`, `dp2-dcp2-hybrid`), `shape-pd-ratio-instances`, `decode-kv-capacity`; neighbours:
  `mtp-depth`, `draft-quantization`, `prefill-mtp-seed` (under DCP the seed is not remapped to local slots: open).
- Cheap analysis before a GPU run on a new model: (a) code read with LSP/serena of
  `python/sglang/srt/speculative/spec_utils.py` `sample_simulated_acc_len` / `generate_simulated_accept_index`, the
  harness `engine.sh` expansion of `DECODE_SIMULATE_ACC_LEN`, and the PD draft-state transfer (locate it by grepping
  "state component count mismatch"; module not named in the sources); (b) search upstream issues/PRs for the simulation
  env vars and that error string, and check where your simulated value came from (GLM-5.2: 3.61 from InferenceX, 2.99
  from Infera PR #209, ATOM kit - neither measured on this stack); (c) read the decode-log `accept len` lines, per-rank
  `sglang:spec_accept_length` + `spec_verify_calls_total`, and `return_spec_tokens_details` per request. Decisive: the
  launch line contains `SGLANG_SIMULATE_ACC_LEN` -> the gauge is an echo, no experiment on it is meaningful; an offline
  real K-ratio close to the simulated ratio (here 0.828) -> no e2e K re-run needed; PD real acceptance far below a
  colocated server on the same eval -> fix wiring before any perf run.

## Mechanism (evidenced)

Code read (SGLang v0.5.22-based overlay, `python/sglang/srt/speculative/spec_utils.py`,
`sample_simulated_acc_len` and `generate_simulated_accept_index`; the earlier v0.5.19 read cited lines 401-434):

- `match-expected` draws ONE length per verify step for the whole batch: floor(v) with weight 1-frac(v), ceil(v) with
  weight frac(v) (3.61 -> 3 with weight 0.39, 4 with weight 0.61), clamped to [1, K+1].
- The accept index is set to the first n positions of every request regardless of verification;
  `num_correct_drafts` is filled with n-1.
- `real-draft-token` writes the draft's candidate tokens into the forced-accepted positions and the target's token at
  the bonus position; `fixed` mode writes a constant token id instead.

Hence: per-step cost and committed-token count follow the forced value, the emitted text follows the unverified draft,
and every output-token-derived figure describes the draft, not the target. Input-side throughput and TTFT mechanics
are unaffected by the token content (stated in the source; not separately tested).

Arithmetic check on the recorded pairs (topk 1, K=5): rate = (length - 1) / 5 holds for the logged values (2.15 ->
0.23; 3.55 -> 0.51). Why acceptance is input-driven: the experiment shows the dependence; "how predictable the output
is for a one-layer draft" is the interpretation offered in the source, not separately tested.

## Sub-items

### Simulation semantics (method)
See Mechanism. Use: hold speculative behaviour constant while sweeping another variable; carry the simulated value
in every result label; keep a separate real-acceptance correctness run per stack.

### Offline per-request measurement (method)
`code/acc_build.py`, `code/acc_build_real.py`, `code/acc_bench.py`, `code/acc_analyze.py`. Accept length = completion
tokens / `spec_verify_ct`, pooled and per request; histogram mean cross-checks it (2.606 vs 2.605 etc.). Implied
constant per-position acceptance p solves 1 + p + ... + p^K = length (K5 AgentX-like greedy 0.678; real 0.826).

### Live gauge reading (tool)
`code/accept_gauge_read.py` (before/after, active ranks only, bar on min length) reproduces the realacc C40 verdict
(4/4 active, min 2.1500, mean 2.5868, PASS). `code/mtp_sampler.sh` for a time series with verify calls and running
requests.

### Input dependence and config attribution (method)
`code/acc_by_input.sh`. A 25-row first-hand argv diff of three real-acceptance runs (4.69 probe, 2.57 C72, 2.57 C40)
excluded shape and base image; `index_share_for_mtp_iteration` and custom AR differed only between the probe and the
AgentX runs, fully confounded with the workload: verdict suspended. The input experiment showed configuration is not
needed to explain the gap (weaker than "configuration is identical").

### PD wiring check (method)
See Result D. The teammate's root-cause: with the prefill leg launched without speculative args, the transfer carried
no draft-layer KV / sparse-index K, and the decode draft layer read uninitialized memory (also seen as a cold/warm
step-time drift in the draft indexer's top-k scatter kernel). Second-hand.

## Sources

- pack-up glm52-agentx-c40-realacc (2026-09-18): README headline and AgentX C40 result, notes §1, §2, §4, results/accept.
- pack-up glm52-mtp-garbled-decode-rootcause (2026-09-18): README result matrix and scope correction, notes §7d, §8.
- pack-up glm52-1p1d-samerail-c32-c40 (2026-09-18): README headline, notes §8, results c40 AgentX json.
- pack-up glm52-agentx-t2sweep-simacc (2026-09-20): notes §1; spec sweep-driver log (Rung 1, 1f).
- pack-up glm52.p8d8.agentx-sweep (2026-09-20): analysis accept_length_is_input_driven, accept_length_config_diff;
  scripts mtp_sampler, acc_by_input, probe_mtp.
- pack-up glm52.samenode-p4d4.agentx-c40 (2026-09-22) results RESULT; glm52.samenode-triton-idxshare.c40-full
  (2026-09-23) REPRODUCE §6.
- pack-up glm52.v0521-offloaderv2 (2026-10-15) round ofs0; glm52.ppda-pp4-dpa4-kf (2026-10-23) rounds ppda1/ppda2.
- pack-up glm52.llrepro-k3-mtp (2026-10-26): acceptance/ (start, build, build_real, bench, analyze, results summary).
- optimization ledger §A (rows 27, 30) and §A2; weekly report 2026-10-19..26 (key findings, issues and risks).
- bench kit glm5p2_pd: engine.sh (decode simulation env), config.sh / config.full.sh, README §5 correctness.
- teammate's notes (second-hand): 2P1D v0.5.21 result §2.13; 2P1D v0.5.22 README (PP4 / DCP4 correctness runs).
- SGLang v0.5.22-based overlay source: speculative/spec_utils.py (code read).
