# MTP depth K3 (EAGLE 3/1/4) vs K5 (5/1/6)

## Purpose

The speculative depth K of an MTP / EAGLE draft (SGLang `--speculative-num-steps K --speculative-eagle-topk 1
--speculative-num-draft-tokens K+1`) sets how many draft passes run per decode step (K) and how many rows per request
the target model verifies (K+1). It is a decode-step-cost knob. It matters when the **decode leg is the limiter at
high batch** (here: PD-disaggregated, decode-bound at C96, decode GPU 100 %, KV usage ~0.90), because then every
extra verify row and draft pass is paid by every request in the batch.

Transferability: **[arch:MTP]** (any model with an MTP/NextN or EAGLE draft served with chain speculation, topk 1).
The specific numbers are GLM-5.2-specific; the trade-off and the measurement discipline transfer.

Takeaway for a new model: on GLM-5.2, dropping from K5 (5/1/6) to K3 (3/1/4) on both PD legs cut the decode step p50
from 55.3 to 44.6 ms and raised the AgentX score from 44,432 to 46,565 tok/s/chip (+4.8 %, single run, run-to-run
spread about +-0.9 %). It also shrank the decode verify CUDA graph from 10.51 to 7.46 GB per rank, and that headroom
is the likely (inferred) reason the later decode `--mem-fraction-static 0.95` (+1.1 %, llr33, also with FP8 draft +
GEMM csv) ran cleanly where 0.95 had aborted at K5 on an earlier stack (llr8). **But the comparison rests
on simulated acceptance lengths (2.99 at K3, 3.61 at K5), not on measured ones**; real acceptance on AgentX-style
prompts was lower for both (K5 2.67-2.81, K3 2.32-2.61). So: treat K as a sweepable knob, simulate each K at its
measured real accept length on your workload (use a benchmark's golden value per K only when the objective is
comparability with that publication; handbook `references/tuning-flow.md`, step 1), re-check every memory-dependent knob
after changing K, and never read a simulated-acceptance score as a correctness result.

## Tree position

- Parent handoff: `spec-decoding` (Speculative decoding (EAGLE / NextN MTP)).
- Ancestors: `spec-decoding` -> `root`.
- Child handoffs: none.
- Sub-items covered inline (no tree node of their own): verify-graph memory freed by K3 (section "Sub-items" A);
  simulated acceptance decides K3-vs-K5 (B); golden acceptance per K and choosing K per concurrency / topology (C);
  cross-engine MTP depth comparability (D).
- Cross-links (edges from tree.final.json):
  - `enables -> decode-mem-fraction` (K3's smaller verify graph left room for decode mem 0.95).
  - `validated-by -> acceptance-measurement` (real vs simulated acceptance, K3 and K5 measured on the same requests).
- Incoming links: `decode-mem-fraction` has `enabled-by -> mtp-depth`; `decode-kv-capacity` has
  `traded-off-by -> mtp-depth`; `case-llrepro-48k` has `exercised -> mtp-depth`. Siblings under `spec-decoding`: `draft-quantization`
  (draft FP8 stacked on K3: +1.0 %), `index-share-for-mtp`, `prefill-mtp-seed` (the prefill must carry the same EAGLE
  flags), `spec-cache-interactions`.

## How to run

Knobs (SGLang EAGLE path; GLM-5.2 NextN draft):

| knob | K5 (reference) | K3 (lever) | where |
|---|---|---|---|
| `--speculative-num-steps` | 5 | 3 | **both** legs (prefill and decode) |
| `--speculative-eagle-topk` | 1 | 1 | both legs |
| `--speculative-num-draft-tokens` | 6 | 4 | both legs |
| `SGLANG_SIMULATE_ACC_LEN` (perf runs only) | 3.61 | 2.99 | decode env only (the kit's `SIM_ACCEPT_LEN`, set in the decode branch of its worker script; code read) |
| `SGLANG_SIMULATE_ACC_METHOD` | `match-expected` | `match-expected` | set with the above |
| `SGLANG_SIMULATE_ACC_TOKEN_MODE` | `real-draft-token` | `real-draft-token` | set with the above |

The kit appended the K flags to `PREFILL_EXTRA_ARGS` and `DECODE_EXTRA_ARGS`; the last occurrence of a flag on the
command line wins (standard argparse behaviour), so appending overrides the kit's built-in 5/1/6; the live server
args were not captured in the kept key lines, so confirm them in your own log. Nothing else changed vs the reference
run (site-file diff: only `SIM_ACCEPT_LEN` and the appended K flags).

Procedure (see `items/command`; a guide, adapt it to your kit):
0. Before spending GPU hours, do the cheap analysis in "Open directions" (is the decode the binding stage, what is the
   real accept length per K on your prompts, what does the step-time vs K arithmetic predict). Run the e2e A/B only
   when that analysis leaves K3-vs-K5 (or K4) undecided.
1. Establish the reference at the target concurrency (here llr24 = the C96 stack at K5, 44,432).
2. Pick the acceptance value per K. With a benchmark that prescribes a golden acceptance per K (InferenceX: GLM-5.2
   thinking_on K3 2.99, K4 3.33, K5 3.61) you may choose K; use its golden value when the objective is comparability
   with that publication. Otherwise (and without a golden value), measure real acceptance on representative prompts
   for each K you consider and simulate each K at its measured value (sub-item B and `acceptance-measurement`;
   handbook `references/tuning-flow.md`, step 1). GLM-5.2 golden values overstate real AgentX-like acceptance (K5 2.67-2.81 / K3
   2.32-2.61 offline) and the K-ratio (real K3/K5 0.87-0.93 vs 0.828 simulated), so the +4.8 % below is a
   simulated-acceptance result.
3. Change K on **both** legs (the prefill seeds the decode draft KV; see `prefill-mtp-seed`) together with the
   acceptance value, keeping everything else as in the reference.
4. Useful readings: score (tok/s/chip), qps, TPOT, decode step p50/p90, the decode log lines `Capture target verify
   CUDA graph end ... mem usage=... avail mem=...` and the final `available_gpu_mem=`, and `max_total_num_tokens`.
5. Keep if the score gain clearly exceeds the run-to-run spread (here about +-0.9 %) and the step time moved; then
   consider re-testing memory-bound knobs (mem fraction, graph cap) that failed at the old K, and re-collecting
   untuned GEMM shapes (the verify width changes M).
6. Correctness: before shipping, run a separate real-acceptance correctness check; the simulated score says nothing
   about output.

## Result

All e2e: GLM-5.2 MXFP4, PD 4+4 cross-node, prefill PP4xTP1 (chunk 8192) on <prefill-node> GPU4-7 -> decode TP4/DP4
DP-attention on <decode-node> GPU4-7, Mooncake RDMA, AgentX 3600 s, C96, single run (A1 only), simulated acceptance.
Run ids are labels from the campaign: llr24 = the C96 K5 stack (reference), llr27 = llr24 + K3.

| run | change vs llr24 | score tok/s/chip | delta | qps | TPOT ms | decode step p50 / p90 ms | TTFT p50 / p90 s | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|---|
| llr24 | reference, EAGLE 5/1/6, sim 3.61 | 44,432 | - | 2.942 | 17.6 | 55.3 / n/a | 5.51 / 16.27 | 2026-10-26 | reference | experiment |
| llr27 | EAGLE 3/1/4 both legs, sim 2.99 | 46,565 | +4.8 % | 3.041 | 15.4 | 44.6 / 54 | 5.20 / 15.04 | 2026-10-26 | kept | experiment |
| llr30 | llr27 with sim 2.91 (acceptance sensitivity) | - | - | - | - | - | - | 2026-10-26 | void (cancelled by the user: not a perf item) | - |

Noise band: about +-0.9 % run-to-run on these stacks (later stack replicate pair: 0.2 %). Replicates of llr27: none.
ISL was 119,883 (llr24) vs 121,548 (llr27), i.e. the mix did not get shorter.

Decode memory (per rank, decode log key lines, mem fraction 0.93, verify graph bs list of 27 sizes 1..64):

| quantity | K5 (llr24) | K3 (llr27) |
|---|---|---|
| target verify CUDA graph mem usage | 10.51 GB | 7.46 GB |
| avail mem after verify capture (DP0) | 10.42 GB | 13.47 GB |
| draft decode graph mem usage | 1.17 GB | 0.65 GB |
| draft extend graph mem usage | 1.58 GB | 1.08 GB |
| final `available_gpu_mem` | 7.66 GB | 11.74 GB |
| `max_total_num_tokens` (KV pool) | 2,920,128 | 2,920,128 |

The KV pool did not grow by itself at the same mem fraction; the freed memory shows up as free memory, which later
runs converted:

| later run | change | parent | score | delta | status |
|---|---|---|---|---|---|
| llr25 | graph cap 64 -> 80 at **K5** | llr24 | - | - | failed: HSA out of resources 28 min in, 5.85 GB free after capture |
| llr31 | graph cap 64 -> 80 at **K3** | llr27 | 46,406 | -0.3 % | neutral: no OOM (9.5 GB free), cap never binds (per-rank running p90 18) |
| llr33 | decode mem 0.93 -> 0.95 at K3 + draft FP8 + GEMM retune | llr32 (47,447) | 47,957 | +1.1 % | kept; KV tokens +4.2 %, no HSA errors (0.95 at K5 had failed with HSA out of resources in llr8, 2026-10-24, on an earlier stack, so the K3 attribution is inference) |

Decode step p50 over the week went 55.3 (llr24) -> 42.3 ms (stack llr35r); per-run deltas attribute K3 -10.7 ms,
draft FP8 -1.3, GEMM retune -1.2.

Real acceptance (offline, single TP4/DP4 server on a separate 4-GPU <tuning-node>, bf16 draft, no simulation, no
fused flags, custom all-reduce off; accept length = completion tokens / verify steps):

| request set | K5 greedy / sampled | K3 greedy / sampled | simulated in e2e (K5 / K3) |
|---|---|---|---|
| AgentX-style synthetic, 40 req (Shakespeare filler as aiperf, ignore_eos) | 2.806 / 2.667 | 2.605 / 2.317 | 3.61 / 2.99 |
| real coding prompts, 16 req | 3.920 / 3.812 | 3.242 / 3.124 | 3.61 / 2.99 |

Arithmetic on these tables (inference, no e2e run with real acceptance): K3/K5 accept-length ratio is 0.828 simulated,
0.928 / 0.869 on AgentX-style prompts (greedy / sampled) and 0.827 / 0.820 on coding prompts. Accepted tokens per
verify row under the simulated values: K3 2.99 / 4 = 0.75, K5 3.61 / 6 = 0.60.

## Environment

- Hardware: AMD Instinct MI355X (gfx950), 8 GPUs used: <prefill-node> GPU4-7 (prefill), <decode-node> GPU4-7 (decode),
  8 RDMA NICs per node (Mooncake transfer engine, all rails registered).
- Software: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches), the teammate's 4+4 PD kit with our hooks,
  a kernel team's decode-kernel overlay mounted on the decode, model GLM-5.2 MXFP4 at `${MODEL_DIR}`.
- Benchmark: InferenceX AgentX client (commit 918524ff94045b3f091115f1051c22a8588edf2b), dataset
  semianalysisai cc-traces-weka-062126, 3600 s, CONC 96, score = total tok/s per GPU over 8 GPUs.
- Details in `items/env/environment.md`.

## Watch out

- **Simulated acceptance decides the verdict.** `SGLANG_SIMULATE_ACC_LEN` forces the accepted count; the K3 win was
  measured with 2.99 vs 3.61 (benchmark convention), not with the model's real acceptance. A sensitivity run (llr30,
  sim 2.91) was cancelled, so the slope of the score vs the acceptance value is unmeasured.
- **Simulated score != correctness.** A later stack built on K3 (llr35) garbled output under real acceptance while
  scoring normally; a teammate's bisect (second-hand, unfinished) points mainly at `SGLANG_PP_COMM_OVERLAP=1` plus
  decode custom all-reduce, so K is not implicated but the cause is not established here. On the offline node the kit's decode flags
  `--enable-fused-qk-norm-rope --enable-aiter-allreduce-fusion` with custom all-reduce gave garbage (flag not
  isolated); all e2e runs here carried them.
- **Both legs.** The prefill must carry the same EAGLE flags as the decode (draft KV seed); change K on both.
- **Memory side effects.** K changes verify/draft graph memory; a knob that OOMed at one K can be fine at another
  (graph cap 80, mem 0.95). Re-run them after a K change, one variable at a time.
- **GEMM shapes move with K.** K3 hit 10 GEMM M values that K5 did not ("not found tuned config" -> torch fallback);
  re-collect untuned shapes after changing K.
- **Single run.** llr27 has no replicate; +4.8 % is about 5x the spread, but the exact size is one sample.
- **Cross-engine comparisons** (sub-item D): engines differ in K, acceptance value and how simulated acceptance is
  drawn; normalize before comparing.
- Open: the score with real acceptance at K3 vs K5 on this stack (never run e2e); whether K4 (golden 3.33) beats K3
  at C96/C104 (not run).

## Open directions

- GLM-5.2 numbers here are priors, not rules. Not tried / not isolated: K4 (golden 3.33) at C96/C104; the K3-vs-K5 score with real acceptance (never run e2e);
  the acceptance-sensitivity run (llr30, sim 2.91, void); a replicate of llr27; the split of the 10.7 ms step saving
  between draft passes and verify width; the K3 share of the decode mem 0.95 gain (llr33, inferred from llr8 on an
  earlier stack); the kit's fused decode flags under real acceptance (garbage on the offline node, not isolated).
- When it could flip (inference): throughput scales with accept length / step time; at C96 the K3/K5 step ratio was
  44.6/55.3 = 0.81, so K3 wins while the K3/K5 accept-length ratio stays above about 0.81 (simulated 0.828, real
  AgentX-style 0.87-0.93, real coding 0.82-0.83: the coding case is near break-even). A lower decode batch, a
  decode that is not the binding stage, or a draft with higher acceptance at depth can favour a deeper K; ATOM used
  K3 for 1P1D, K4 for 1P2D, K5 for 1P3D and the GB300 Dynamo+SGLang points all used K5 (second-hand).
- If this lever stalls: re-diagnose the binding stage (`decode-bound-diagnosis`, `decode-step-anatomy`), then look
  at structure rather than K: P:D ratio / instance count (`shape-pd-ratio-instances`), decode layout DPA vs DCP
  (`decode-dpa-vs-dcp`), decode KV capacity (`decode-kv-capacity`), draft cost (`draft-quantization`,
  `index-share-for-mtp`).
- Cheap analysis before a GPU run on a new model:
  - Code: the simulated-acceptance path in SGLang `spec_utils.py` (one length per verify step for the batch,
    lines 456-470) and the kit `worker.sh` env wiring; the EAGLE verify/draft CUDA-graph capture (open with
    LSP/serena) to estimate graph memory per K.
  - Upstream: search sglang issues/PRs for `speculative-num-steps`, `SGLANG_SIMULATE_ACC_LEN`, EAGLE graph memory;
    GLM-5.2 examples: Infera PR #209 (K3 2.99 value, ATOM acceptance spread), InferenceX `glm5.2_mtp.yaml`.
  - Metrics: decode GPU busy, KV usage and step p50 at the target concurrency (is the decode binding?); offline
    real accept length per K on representative prompts (`acceptance-measurement`); verify graph `mem usage` lines.
  - Decisive / unnecessary: if the decode is not the binding stage, skip the K A/B. If the measured accept-length
    ratio is far from the step-time ratio (here about 0.81) the arithmetic already picks K; run e2e only near
    break-even or when the freed graph memory is what you want (inference).

## Mechanism (evidenced)

- Per decode step, K3 runs 3 draft passes and verifies 4 rows per request; K5 runs 5 and verifies 6 (configuration).
  Decode step p50 fell 55.3 -> 44.6 ms (experiment). Which share comes from draft passes vs verify width was not
  measured separately.
- Verify graph memory 10.51 -> 7.46 GB per rank (decode log, experiment).

## Sub-items

### A. K3 frees decode graph memory (verify graph 10.5 -> 7.5 GB)
See the memory table above. Free memory after verify capture 10.42 -> 13.47 GB; final available 7.66 -> 11.74 GB at
the same mem fraction 0.93. This headroom allowed graph cap 80 without OOM (llr31, neutral) and decode mem 0.95
(llr33, +1.1 %, kept), both of which failed at K5 (llr25: one-variable vs llr24; llr8: an earlier 2026-10-24 stack, so
that attribution is inference). Lesson: speculative depth changes graph memory;
re-check mem fraction and graph caps after changing it.

### B. Simulated acceptance decides K3-vs-K5 and hides correctness
All e2e runs set `SGLANG_SIMULATE_ACC_LEN` (3.61 at K5 from InferenceX, 2.99 at K3 from the ATOM kit, Infera PR #209)
with `SGLANG_SIMULATE_ACC_METHOD=match-expected` and `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token` (kit
`worker.sh`, code read). The real-acceptance table above was measured with the same requests sent to a K5 and a K3
server (greedy: temperature 0; sampled: temperature 1.0, top_p 0.95, seed 1234; `return_spec_tokens_details`).
Lessons: compare depths with measured acceptance ratios too; run a real-acceptance correctness probe separately.

### C. Golden acceptance per K; K may be chosen per concurrency / topology
InferenceX golden AL file for GLM-5.2 (glm5.2_mtp.yaml, thinking_on; measured with SPEED-Bench on the FP8 model,
B300, vLLM MTP, coding set, temperature 1.0, top_p 0.95): K1 1.84, K2 2.50, K3 2.99, K4 3.33, K5 3.61, K6 3.78,
K7 3.91, K8 4.06 (official source). Rule as read by a teammate: K may be chosen, the acceptance value may not be
invented. The ATOM points in InferenceX used K3 for 1P1D, K4 for 1P2D, K5 for 1P3D (second-hand); the GB300
Dynamo+SGLang points all used K5. Lesson: under synthetic acceptance K is a compute vs tokens-per-step trade; prefer a
lower K when the decode batch is large and decode-bound.

### D. Cross-engine MTP depth comparability
ATOM K3 at forced AL 2.99 verifies 4 rows per request (160 rows at batch 40); SGLang EAGLE 5/1/6 at 3.61 verifies 6
(240 rows) after 5 draft passes: 0.75 vs 0.60 accepted tokens per verify row. SGLang draws one simulated length per
verify step for the whole batch (`spec_utils.py:456-470`), ATOM draws per token per request
(`rejection_sampler.py:238-241`) (code read in our cross-engine analysis report). The per-row ratio is arithmetic
on configured values (inference), not a measurement. Real MTP acceptance in ATOM "varies
between 0.59 and 0.82 across machines and configurations, cause unknown" (Infera PR #209 description, second-hand;
the unit is not stated, so it is not comparable with the accept lengths above). Lesson: normalize K and the acceptance method before
comparing engines; a shallower K can win throughput at high batch.

## Sources

- pack-up llrepro-k3-mtp (2026-10-26): README (E2E table, real acceptance), notes.md, REPRODUCE.md, sites/llr27,
  results/llr/llr27-c96 and llr26-c96 decode key lines, results/llr/summary.txt, acceptance/ (start.sh, bench.py,
  analyze.py, results/summary.md).
- pack-up llrepro-c96-bottleneck (2026-10-26): results/llr/llr24-c96 decode key lines and summary.
- pack-up llrepro-k3-fp8-gemm-mem (2026-10-27): README table (llr29-llr36), notes.md (graph cap 80, decode mem).
- pack-up llrepro-c104-tail (2026-10-28): scripts/worker.sh (simulated-acceptance env wiring).
- optimization ledger (OPT_LEDGER.md) rows A-27, A-29, A-30, A-31, A-33, B P10; campaign poll log 2026-10-26.
- cross-engine analysis atom-dynamo-vs-sglang (2026-10-23): REPORT.md section 1 and P10, analysis.md.
- teammate notes gb300-atom-pd-analysis (2026-10-21) section 1 and evidence/glm5.2_mtp-golden-al.yaml.
- weekly report 2026-10-19..26.
