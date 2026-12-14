# Case: decode custom all-reduce garbles the MTP path

## Purpose

This is a correctness case study, not a throughput lever. On ROCm (MI355X, aiter), SGLang's custom all-reduce
(`ca_comm`, aiter `CustomAllreduce`) is on by default and is a small decode optimization. During the GLM-5.2 tuning
campaign it was the cause of garbled output twice, in two different deployments, and a suspect a third time:

1. **PD decode, SGLang v0.5.19, TP4 / DP4 DP attention, EAGLE MTP, real acceptance (2026-09-18).** The first token
   was right and every later token degenerated (`1!!!!!!!!!!!`, word salad); measured MTP acceptance collapsed to
   accept length 1.25 / accept rate 0.05. A five-round, one-variable bisect (R03-R07) isolated decode custom
   all-reduce; `--disable-custom-all-reduce` on the decode leg alone restored coherent text and accept length
   2.55-3.05. Mechanism not established.
2. **Aggregated (non-PD) TP4 + DP4 attention (teammate, 2026-10-19..23; reproduced on stock upstream v0.5.19 / v0.5.20 /
   v0.5.22 images and on v0.5.21 / v0.5.22-based images).** About a quarter of GSM8K answers degraded mid-decode under
   sustained concurrency, also with MTP off (61/200 garbled), so here it was not specific to the speculative path.
   Root cause found by a teammate (code read +
   experiments): under CUDA-graph capture, aiter `CustomAllreduce` is built with `enable_register_for_capturing=True`,
   i.e. it registers the graph-pool input tensor with its peers; when eager EXTEND steps alternate with decode-graph
   replays, peers read stale data on replay. A 4-line patch that stages the captured all-reduce input through the
   pre-registered IPC pool ("capture copy-in") removed the garble while keeping custom all-reduce.
3. **PD decode, v0.5.22-based image, the 48k stack (llr35 = the best-stack config of 10-27; teammate bisect,
   2026-10-27, second-hand).** Decode custom all-reduce was a
   second suspect for short-prompt "bad-start" garbles in 200-prompt probes, but it did not reproduce on 1319 prompts
   once the main cause (a PP prefill race, see `pp-comm-overlap`) was patched.

What custom all-reduce buys on a PD decode is small: +0.4 % score / TPOT -4.8 % on our 4+4 stack (llr6 vs llr5),
+0.2 % on the teammate's 4+4 kit (second-hand), +0.7 % at C40 and -4.2 % at C56 for turning it off on the v0.5.19 stack
(all single runs under simulated acceptance).

Transferability: **[agnostic lesson, ROCm specifics]**. The lesson (a collective-kernel fast path can be numerically
wrong only under certain message shapes or graph/eager interleavings; it hides behind simulated acceptance) applies to
any model and any vendor. The specific bug (aiter `CustomAllreduce` registered-capture path) applies to SGLang on ROCm
with DP attention + CUDA graphs.

Takeaway for a new model: make **custom all-reduce on/off** one of the first two axes of any garble bisect (with
MTP on/off), test it per parallel shape (TP4 garbled, TP8 was coherent), with real acceptance, and decide by the
measured gain, which on a PD decode was within noise. If you keep it on, prefer a build with the capture copy-in
patch and still run the real-acceptance gate (`correctness-gates`).

## Tree position

- Parent handoff: `correctness` (Correctness under performance tuning).
- Ancestors: `correctness` -> `root`.
- Child handoffs: none.
- Sub-items covered inline: none in the tree; this handoff covers inline the September bisect (R03-R07), the
  TP8 counter-example, the throughput cost of `--disable-custom-all-reduce`, the aggregated-deployment root cause and
  copy-in patch, and the October PD re-check (sections "Result" and "Sub-items").
- Cross-links (edges from tree.final.json):
  - `method -> garble-bisect-method` (this case is the worked example of that method: read the signature, MTP off
    first, 2x2 designs, remove-one / add-one, compare against the last known-good).
  - `related -> decode-collectives` (custom all-reduce as a decode perf knob under DP attention).
- Incoming links: `decode-collectives` has `hazard -> custom-ar-garble`; `case-v0519-start` has
  `exercised -> custom-ar-garble`.

## How to run

Knobs:

| knob | effect | where |
|---|---|---|
| `--disable-custom-all-reduce` | custom all-reduce (`ca_comm`) not initialized; collectives fall back to RCCL. On SGLang/ROCm it also turns off QuickReduce (`qr_comm`) | decode engine args only (the prefill in our shapes had either no TP collectives (PP4 x TP1) or was never implicated) |
| launcher hook `DECODE_CUSTOM_AR=1` / `DECODE_NO_CUSTOM_AR=1` / `DECODE_EXTRA_ARGS=--disable-custom-all-reduce` | how our kits toggled it (strip or add the flag on the decode role only) | site env |
| `AITER_ALLREDUCE_FUSION=0` (kit hook) | drops `--enable-aiter-allreduce-fusion` (SGLang has only the positive store_true flag, so the kit needed a conditional) | decode engine args |
| `SGLANG_AITER_CAPTURE_COPY_IN=1` | stages aiter custom all-gather / reduce-scatter inputs through the pre-registered IPC pool under graph capture. Stock SGLang does **not** apply it to the all-reduce; with `items/code/ar-capture-copy-in.patch` it does | engine env |
| `ROCM_QUICK_REDUCE_QUANTIZATION` | the base image sets `INT8` (lossy QuickReduce); code default `NONE`. Not the garble cause here (see Result), but know it is on | engine env |
| `SGLANG_SIMULATE_ACC_LEN` | must be **unset/empty** for any correctness run; forced acceptance hides this bug | decode env |

Procedure for a new model (see `items/command`). Treat it as a guide, not a checklist: skip or reorder steps that
your analysis already settles, and do not spend effort polishing trivia; the real-acceptance and content checks are
the parts that protect correctness.

0. Analyse before launching (cheap, no GPU): read the custom all-reduce dispatch and capture path in your engine
   (see "Open directions" for the functions), check whether your aiter build registers graph-pool inputs under
   capture, and search upstream issues/PRs. If the code shows the registered-capture path is not taken on your
   shape, or a copy-in fix is already present, the bisect below may reduce to one gate run.
1. Start from the throughput config with **real acceptance** (unset `SGLANG_SIMULATE_ACC_LEN`; in our kit
   `DECODE_SIMULATE_ACC_LEN=""` worked only because the config used `${VAR-default}` with a single dash).
2. Probe: 16 identical temperature-0 requests (e.g. "What is 2+2? ..."), a nonce echo
   ("Reply with exactly: BASELINE_OK_<nonce>"), then the full gate (GSM8K-style 200 prompts at concurrency 64,
   1319 for rare events, long-context needle/long-prefix at 16k+). Read per-rank `spec_accept_length` only from ranks
   whose counters moved. Classify coherence by eye.
3. If garbled with "first token right, later degenerate": bisect one variable per round against that failing
   control, writing down beforehand what each outcome means:
   - R04: MTP off (`DECODE_MTP=0`). Clean -> the fault needs the speculative path.
   - R05: decode `--disable-custom-all-reduce`, MTP on. Clean -> custom all-reduce is the discriminator.
   - R07: custom all-reduce back on, aiter all-reduce fusion off. Still garbled -> custom all-reduce misbehaves on
     its own; no narrower knob on that axis.
   - Also remove any other fix you added on the way (R06) to see whether it is needed.
4. Verify the engine actually ran what you intended from its own dump (`server_args` / `server_info`:
   `disable_custom_all_reduce`, `enable_aiter_allreduce_fusion`, `speculative_algorithm`), not from the launcher.
5. Decide on cost: A/B `--disable-custom-all-reduce` for throughput at more than one concurrency (our cost
   changed sign between C40 and C56) and compare with the noise band.
6. Suggested decision rule: if custom all-reduce on is garbled on your shape, ship with it off unless a copy-in style
   fix passes the full real-acceptance gate (a correctness requirement); if it is clean, keeping it is worthwhile
   when the measured gain exceeds noise. A re-gate is advisable after a change of TP size, graph sizes, MTP depth or
   aggregated vs PD mode.

## Result

Summary: on v0.5.19 PD decode TP4 / DP4 with real acceptance, custom all-reduce on gave 0/16 coherent replies (R03,
accept min 1.00) and `--disable-custom-all-reduce` gave 8/8 (R05, accept min 2.8625) - status fixed, experiment, one run
per round. The throughput cost of the fix on PD decode was within noise (+0.7 % at C40, -4.2 % at C56; custom AR on
was worth +0.4 % / TPOT -4.8 % on the October stack), single runs. A teammate's aggregated-deployment root cause and
copy-in patch, and a clean v0.5.22 PD gate with custom AR on, are second-hand. All tables also in
`items/result/runs.csv`.

### R03-R07: the September bisect (experiment, v0.5.19, PD 1P1D, decode TP4 / DP4 DPA, EAGLE 5/1/6, real acceptance)

Cross-node `<prefill-node> -> <decode-node>`, 4 GPUs per leg, `index_share_for_mtp_iteration=false` in every round,
2026-09-18. "Coherent" = human-classified replies to the identical temperature-0 request; accept length = per-DP-rank
`spec_accept_length` after load. Accept bar >= 2.0.

| round | single change vs parent | custom AR | aiter AR fusion | NextN fusion fix | MTP | coherent | accept length per rank (dp0..dp3) | min | verdict |
|---|---|---|---|---|---|---|---|---|---|
| R03 | failing control: fusion-fix image + real acceptance | on | on | in | EAGLE | **0/16** | 1.0000 / 1.0000 / 2.8125 / 1.0000 | 1.00 | FAIL |
| R04 | R03 + `DECODE_MTP=0` | on | on | in | off | 16/16 | n/a | n/a | PASS |
| R05 | R03 + decode `--disable-custom-all-reduce` | **off** | on | in | EAGLE | **8/8** | 2.8875 / 3.0500 / 2.8684 / 2.8625 | 2.8625 | PASS |
| R06 | R05 with the un-patched image | off | on | **out** | EAGLE | 8/8 | 2.8000 / 2.8125 / 2.5500 / 2.6250 | 2.5500 | PASS |
| R07 | R03 + `AITER_ALLREDUCE_FUSION=0` | on | **off** | in | EAGLE | **0/16** | 2.5125 / 3.6456 / 1.0000 / 1.0000 | 1.00 | FAIL |

Before the fix the failing stack read accept length 1.25 / accept rate 0.05 (healthy ~3). Status: **fixed** (by
`--disable-custom-all-reduce` on the decode). Evidence: experiment, one run per round. Also: 0 Mooncake transfer
failures and 0 router affinity 503s in R05/R06; nonce reproduced exactly.

Scope limits recorded by the kit itself: all rounds TP4/DP4 and IndexShare off. A parallel TP8 / DP8 session with
custom all-reduce **on**, IndexShare on, simulation off was coherent: 16/16 temperature-0 probes, real accept
length 4.69 (per-rank 4.31-4.88 in a second probe); that run lasted about 26 min. Two variables differ, so neither
result refutes the other.

### Throughput cost of `--disable-custom-all-reduce` on PD decode

| comparison | stack | concurrency | custom AR on | custom AR off | delta of turning it off | date | status | evidence |
|---|---|---|---|---|---|---|---|---|
| t2f vs t2e (3600 s each, same window) | v0.5.19 cross-node 1P1D TP4/DP4 DPA, EAGLE 5/1/6, sim acceptance 3.61, HiCache on, mem 0.85, chunk 32768, IndexShare off | C40 | 157,362 tok/s total | 158,390 | +0.7 % | 2026-09-19 | kept off (mandatory for TP4) | experiment, single runs |
| t2f vs t2e | same | C56 | 122,579 | 117,407 | -4.2 % | 2026-09-19 | kept off | experiment, single runs; C56 was already in the KV-capacity / queueing-saturated regime of that stack (throughput falling with concurrency), so this delta is regime-sensitive |
| llr6 vs llr5 ("llr" = runs of the reproduced 4+4 kit) | v0.5.22-based, PP4 x TP1 prefill -> TP4/DP4 DPA decode + kernel overlay, sim acceptance 3.61 | C80 | 40,937 tok/s/GPU (TPOT 15.7 ms, decode step p50 52.9 ms) | 40,777 (TPOT 16.5 ms, step p50 55.3 ms) | on = +0.4 %, TPOT -4.8 % | 2026-10-24 | kept on (correctness waived) | experiment, single runs |
| teammate 4+4 kit, on vs off | v0.5.22, 4+4, sim acceptance 3.61 | C80 | 37,400 tok/s/GPU (interactivity p90 45.0) | 37,310 (p90 44.3; the kit's 10-22 run, not the same window) | on = +0.2 %; per-step 1-2 ms faster (about 1.5-3 %) | 2026-10-23 | neutral (teammate kept it off) | second-hand experiment |
| llr45 vs llr44 | final stack without PP comm overlap, sim acceptance 2.99 (K3) | C104 | 41,457 (step p50 40.5 ms) | 42,186 (step p50 43.4 ms, +7 %) | off = +1.8 %, inside run-to-run spread; a replicate llr45r gave 37,919 | 2026-10-27 | info | experiment |

Noise: the C80 run-to-run spread on the 4+4 stack is about +-0.9 % (3 runs each of two configs); every row above is
one run per arm, so all of these deltas except TPOT/step time are inside or near noise. Teammate note (second-hand):
on the TP4 + DPA decode, communication is not a large share of the step; the aggregated deployment lost about 15 % of
interactivity p90 with custom all-reduce off (below).

### Aggregated TP4 + DP4 attention: root cause and copy-in fix (teammate, second-hand experiment)

GSM8K 200 prompts at concurrency 64 unless noted, GLM-5.2, MI355X, 4 GPUs. "Garbled" = replies whose text contains
literal chat-template tags (e.g. `</think>`), which only happens when decoding is corrupt, as counted by the teammate's
probe; truncations at `max_tokens` ("runaway") are counted separately and are not in this column.

| variant | SGLang | correct | garbled | note |
|---|---|---|---|---|
| baseline (DPA, MTP, HiCache, fused ops) | v0.5.21 | 0.745 (lm-eval) | 59 | 2026-10-19 |
| baseline with MTP off (custom AR on) | v0.5.21 | 0.685 | 61 | 2026-10-19; MTP is not a necessary condition here |
| baseline + `--disable-custom-all-reduce` | v0.5.21 | 0.985 | 0 | 2026-10-20 |
| baseline + `--disable-custom-all-reduce` | v0.5.22 | 0.975 | 0 | 2026-10-20; v0.5.22 baselines had 53-61 garbled |
| only QuickReduce off (`ROCM_QUICK_REDUCE_QUANTIZATION=NONE`), custom AR kept | v0.5.22 | 157/198 | 44 | stopped early; QuickReduce INT8 is not the cause |
| `SGLANG_AITER_CAPTURE_COPY_IN=1` (stock: AG/RS only) | v0.5.22 | 159/200 | 43 | narrow knobs alone do not fix it |
| `SGLANG_DP_USE_REDUCE_SCATTER=0` | v0.5.22 | 139/200 | 50 | |
| `SGLANG_USE_AITER_AG=0` | v0.5.22 | 135/187 | 50 | |
| minimal config (MTP off, HiCache off), custom AR on | v0.5.22 | 0.690 | 50 | 2026-10-23 |
| minimal, custom AG + RS off, all-reduce kept | v0.5.22 | 0.710 | **50** | the all-reduce op itself is the culprit |
| minimal, `--disable-custom-all-reduce` (control) | v0.5.22 | 0.990 | 0 | |
| minimal, all-reduce capture copy-in only (V1) | v0.5.22 | **0.975** | **0** | all 4 ranks still `Using AiterCustomAllreduce` |
| minimal, copy-in for AR + AG + RS (V2) | v0.5.22 | 0.975 | 0 | |
| V1 with MTP on | v0.5.22 | 0.980 | 0 | |

Necessary conditions found by the teammate: DP attention + decode CUDA graph; garble count tracked the number of EXTEND
steps; custom all-reduce off, DP attention off (pure TP4, 0.980 / 0) or graphs off were all clean. Status: **fixed**
(patch), not merged into Infera PR #210 (the reference PD example) at the time. In a decode profile of this deployment the aiter
custom all-reduce kernel (`cross_device_reduce_2stage`) took 4.7 % of GPU time (teammate). Perf cost of
`--disable-custom-all-reduce` in this aggregated deployment (AgentX C48, simulated acceptance 3.61, single runs):
32,809 -> 33,098 tok/s/GPU (+0.9 %, inside a measured 3.5 % node-to-node spread), interactivity p90 22.5 -> 19.1
(-14.7 %), ITL p90 44.5 -> 52.2 ms, decode ms/token 30.3 -> 31.3.

### PD decode with custom all-reduce on, v0.5.22 (teammate, second-hand experiment)

| check | decode custom AR on (4+8, decode TP8 / DP8 DPA, real acceptance) | same image, off |
|---|---|---|
| smoke | 6/6 | 6/6 |
| GSM8K 1319, conc 64, strict / flexible | 0.9659 / 0.9674 | 0.9666 / 0.9674 |
| 200-prompt probe, conc 64 | 0.985, 0 garbled | - |
| real accept length | median 4.64 | 4.62 |
| long context (128 x ~13.9k tokens, conc 32) | needle 64/64, long-prefix GSM8K 62/64, 0 garbled | 64/64, 62/64 (earlier, aggregated) |

On the 48k stack (llr35 config, 2026-10-27, teammate, second-hand). First bisect round (each variant = llr35 minus one
item, HiCache off, 200-prompt probe): removing decode custom AR cut short-prompt garbles 7 -> 1 (0.945 -> 0.960), but
the main cause was the PP prefill race (`pp-comm-overlap`: removing it gave 0.975 / 0). After that race was patched
("patch v3" = the teammate's third version of the PP prefill KV-send fix): full stack incl. decode custom AR + patch v3:
1319-prompt probe 0.972 / 0 garbled / 0 bad-start, needle 16k 64/64, 100k 16/16. "b3" (stack minus PP comm overlap,
async and custom AR) + custom AR, unpatched: 0.970 / 1 garbled / 0 bad-start on 1319 prompts; "clean-k3" (the kit's
known-clean recipe with K3 MTP) + custom AR: 0.967 / 0 bad-start on 1319 prompts. In 200-prompt probes the
bad-start events (1-3 %) appeared only in variants with decode custom AR on (up to 6 per 200), 0 in all custom-AR-off
variants; on 1319 prompts they did not reproduce. The teammate's inference (not proven): same prefill race, and the
custom-AR association was a 200-sample coincidence. Status: **open / not attributed**.

## Environment

- Hardware: 2 nodes x 8 AMD Instinct MI355X (gfx950); 4 GPUs per leg in every PD run here; RoCE RDMA (ionic NICs),
  Mooncake KV transfer, cross-node `<prefill-node> -> <decode-node>`.
- September runs: `${IMAGE}` = SGLang `0.5.19.dev20260917+ga9fb1c3238` (base `lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260917`)
  + a DSA patch set; optional NextN shared-experts-fusion fix layer. ROCm driver 6.14.14 (host), Ubuntu 24.04.
- October runs: `${IMAGE}` = SGLang v0.5.22-based ROCm image + local patches (aggregated tests also v0.5.21).
- Model: GLM-5.2 MXFP4 (`${MODEL_DIR}`), DSA attention (triton backends), EAGLE / NextN MTP 5/1/6 (K5) or 3/1/4 (K3).
- Details: `items/env/environment.md`.

## Watch out

- **Simulated acceptance hides it.** With `SGLANG_SIMULATE_ACC_LEN` the accept count is forced and output content is
  never checked; from 2026-10-20 most of our throughput configs ran decode custom all-reduce on, with correctness
  waived by simulated acceptance. Never present those as correctness.
- **Shape-dependent.** TP4 / DP4 garbled, TP8 / DP8 was coherent (IndexShare also differed). Re-gate per shape.
- **Aggregated vs PD differ.** Per the teammate (second-hand), the registered-capture garble needs eager EXTEND steps
  interleaved with decode-graph replays (garble count tracked EXTEND-step count; the interleaving itself is inferred,
  not traced); a PD decode runs no EXTEND, and PD decodes with custom AR on passed real-acceptance gates (v0.5.22 TP8,
  and a v0.5.19 3P1D at GSM8K 0.97 per the teammate). The September PD
  failure (v0.5.19, speculative path only, R04 clean) is not shown to be the same mechanism.
- **Garbled can read as high acceptance.** Rejection sampling counts a draft and a target that degenerate to the same
  garbage tail as accepted, so a garbled run could show high accept length (a recognized alternative explanation in our
  TP8 analysis, ruled out there by checking content; not observed as such in these runs). Check content. Conversely,
  by design EAGLE falls back to the target token when the draft is rejected, so low acceptance alone should make
  decode slow, not wrong (design expectation; it is why the September R03 was framed as a bisect step, not a cure).
- **Idle-gauge trap.** A DP rank that served no tokens reports `spec_accept_length 0.0`; read only ranks whose
  counters moved. Accept length and accept rate are different metrics (1.25 vs 0.05).
- **Rank-periodic garbage is a clue, not a localization.** R03's failure mode alternated with period 4 = dp_size and
  one rank read 2.81; it vanished entirely with custom AR off.
- **`--disable-custom-all-reduce` also disables QuickReduce** on SGLang/ROCm; the base image enables lossy INT8
  QuickReduce. Separate the two (QuickReduce off alone did not fix the aggregated garble).
- **The stock knob is misleading.** `SGLANG_AITER_CAPTURE_COPY_IN` defaults to `"0"` while the source comment says
  "Set to 0 to restore it", and it does not cover the all-reduce without the patch.
- **Other flags in the same family:** on a v0.5.22-based image `--enable-fused-qk-norm-rope
  --enable-aiter-allreduce-fusion` with custom all-reduce gave garbage in a test on a third node (bf16 and MXFP4 draft); the
  culprit flag was not isolated.
- **Not every fault is custom AR.** A decode GPU memory access fault seen in the same weeks was tested against custom
  AR and was not it: it faulted with custom AR both off and on (September runs; October g4n4 with custom AR off) and
  went away only with IndexShare off (correlation, faulting kernel not identified). Do not blame custom AR from a
  one-line config diff.
- Single runs everywhere in the cost table; the mechanism of the September PD failure is not established (hypothesis
  only: size-gated branches in `custom_all_reduce.py` (`should_custom_ar`, `_MAX_CAR_SIZE`) reached only by the
  draft / verify message sizes).

## Open directions

GLM-5.2 results here are priors, not rules. Not tried or not isolated around this node:
- The mechanism of the September PD failure (R03 vs R05): the `should_custom_ar` / `_MAX_CAR_SIZE` size-gate idea
  is a hypothesis only; the copy-in patch was never run on that v0.5.19 PD TP4 shape.
- TP4 garbled vs TP8 coherent differs in two variables (TP size, IndexShare); the fused-qk-norm-rope / aiter AR fusion
  culprit flag and the 200-prompt "bad-start" association on the 48k stack are also not isolated / not attributed.
- Cost: every A/B is a single run under simulated acceptance; the copy-in patch has no throughput measurement; it was
  not merged into Infera PR #210 (the reference PD example) at the time.

When the conclusion could flip (inference unless stated): in an aggregated deployment custom AR mattered more
(interactivity p90 -14.7 % with it off; its kernel was 4.7 % of decode GPU time, second-hand), so on a model or shape
where communication is a larger share of the decode step, the "cheap to turn off" verdict may not hold. Conversely an
aiter build that forces copy-in (the teammate's code read: aiter already does so for gfx1250) may remove the
aggregated hazard; MTP off does not make it safe there (61/200 garbled).

If this lever stalls: it is worth +0.2-0.4 % on a PD decode, so look at the decode layout (`decode-dpa-vs-dcp`,
`dcp-step-levers`, `decode-collectives`) or the deployment shape (`shape-pd-ratio-instances`,
`shape-pd-vs-aggregated`) rather than at collective knobs.

Cheap analysis before a GPU run on a new model:
- Read (LSP/serena) `dispatch_custom_allreduce` and `should_custom_ar` / `_MAX_CAR_SIZE` in `custom_all_reduce.py`,
  and the capture copy-in handling in `parallel_state.py` (`SGLANG_AITER_CAPTURE_COPY_IN`); check whether
  `enable_register_for_capturing` is true on your build and whether the all-reduce is covered.
- Search upstream (`gh search issues/prs` in sglang and aiter) for "CustomAllreduce capture", "registered input stale",
  "garbage DP attention MI355X"; the GLM-5.2 reference is Infera PR #210 (no upstream sglang issue was recorded).
- Read engine logs for `Using AiterCustomAllreduce` / `all-reduce capture copy-in` per rank, the server-args dump,
  per-rank `spec_accept_length` (moving ranks only), and the EXTEND-step count in aggregated mode.
- Outcome: copy-in already covering the all-reduce -> one real-acceptance gate decides; a small custom AR kernel
  share in a PD decode profile -> the throughput A/B is likely unnecessary, run it off (inference).

## Mechanism (evidenced)

- Aggregated deployment (teammate code read + experiments, second-hand): on ROCm, `dispatch_custom_allreduce`
  returns `partial(AiterCustomAllreduce, enable_register_for_capturing=not SGLANG_MEMORY_SAVER_CUDA_GRAPH)`, so by
  default the captured all-reduce registers graph-pool tensors (`registered_input=True`). SGLang's own comment in
  `parallel_state.py` for custom all-gather / reduce-scatter says this registered path "makes peers read stale data
  over IPC on replay (garbage rows / NaN under DP attention + TP MoE on MI355X)". Evidence it is the cause: forcing
  copy-in for the all-reduce alone (V1) took 50 garbled -> 0 with custom all-reduce still active.
- September PD failure: **mechanism not established**. Established only that custom all-reduce is the
  discriminator (R03 vs R05) and that it misbehaves without the aiter fusion path (R07), with plain decode clean (R04).

## Sub-items

### What did not cause it (September, ruled out with evidence)
- NextN shared-experts-fusion defect of the GLM DSA draft class: real (code read + log signature), fixed in R03, but
  R03 stayed garbled and R06 was clean without it. Kept as an independent upstream defect.
- Draft CUDA-graph DP-vote patch: falsified by reading the packed 9-element DP sync tensor (one command, no GPU).
- Three "numerics" deltas from a known-good peer kit (`SGLANG_ROCM_FUSED_DECODE_MLA=0`,
  `SGLANG_OPT_USE_TILELANG_INDEXER=1`, `SGLANG_OPT_USE_JIT_NORM=0`) were no-ops on this image by code read; four greps
  replaced three launches and left `--disable-custom-all-reduce` as the one real delta.

### The capture copy-in patch
See `items/code/ar-capture-copy-in.md`.

## Sources

- pack-up mtp-garbled-decode-rootcause (2026-09-18): README (result table, scope correction), notes 1-8, results
  matrix and flags-by-round, the five round configs, REPRODUCE.
- DSA top-k / indexer fault analysis (2026-09-19): section 4 (TP8 coherent cell), section 8 (measured costs).
- pack-up p8d8 agentx-sweep (2026-09-20): accept-length config diff, leader addendum.
- pack-up agentx-t2sweep-simacc (2026-09-20): task spec "corrected MTP config".
- pack-up samenode-p4d4 agentx-c40 (2026-09-22): site config (decode custom AR off mandatory for TP4).
- pack-up llrepro-kf-ar-topk (2026-10-24): results table llr3-llr8.
- optimization ledger (2026-10-28): rows A-6, A-44, A-45, A-45r; config findings C-6.
- patch inventory (2026-10-27): INDEX section 0 (correctness).
- teammate notes mix-v0522-correctness (2026-10-19/20) and prefill-car (2026-10-23) incl. patch; teammate notes
  prefill-opt (2026-10-27), bisect rounds 1-2 and bad-start table.
- pack-up idxshare-maf-fix (2026-10-21): notes 1 (custom AR ruled out for the memory fault).

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/ar-capture-copy-in.patch` (unreleased historical overlay, diff or raw log).
