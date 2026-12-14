# Phase 5 (10-23..10-28): reproduce the 4+4 kit, stack one variable at a time to 48.2k

## Purpose

This is the worked case of the last and largest phase of the GLM-5.2 PD AgentX campaign: **reproduce the strongest
known recipe (a teammate's 4+4 kit, 37,310 tok/s/chip at C80) on our own nodes, then add one variable per run against a
named reference until the stack reached 48,204 tok/s/chip (mean of 3 runs at C104)**, followed by the discovery that
the stack is not output-correct with real MTP acceptance and a measurement of what the correct settings cost.

Transferability: **[specific]** for the numbers and the knobs (GLM-5.2-MXFP4 on MI355X, SGLang v0.5.22-based image,
Mooncake RDMA, InferenceX AgentX). **[agnostic]** for the procedure, which is the part to copy on a new model:

1. Reproduce the best reference recipe on your own hardware to within noise before changing anything (here +0.2 %).
2. Keep one master ledger: every run, one variable, its named reference, score, the supporting counters, and a status
   (kept / neutral / rejected / failed / void).
3. Order the variables by the measured limiter, not by expected size: here the decode step first (kernels, top-k path),
   then prefill PP serialization (async depth, comm overlap), then concurrency, then MTP depth, draft precision,
   untuned GEMM shapes and decode KV memory, then concurrency again.
4. Re-find the concurrency peak after every large step (C80 -> C88 -> C96 -> C104; C108 and C112 were worse).
5. Measure the run-to-run spread and replicate anything that lands inside it.
6. Gate on real-acceptance correctness before a number is published: the 48.2k stack failed that gate.

Takeaway for a new model: after the deployment shape is right, most of the remaining gain in this case came from the
decode step on the verify path (custom kernels +8.0 %, MTP K3 +4.8 %) and from removing prefill PP serialization
(+2.5 %, +1.7 %); many small serving knobs landed inside the ~1 % noise band. The largest single risk was a
performance-only setting (prefill PP comm overlap) that also broke correctness; removing it cost -14.4 % at C104,
while a teammate's chunk-wait patch later fixed correctness with it kept (second-hand).

## Tree position

- Parent handoff: `glm52-case-study` (GLM-5.2 case study: the 20.7k -> 48.2k climb).
- Child handoffs: none.
- Sub-items covered inline: none are assigned; this README covers the phase timeline, the per-run stacking table,
  the limiter readings that chose each next step, the failed / void runs, the garble reckoning, and the process
  lessons.
- Cross-links (edges from tree.final.json):
  - `exercised -> shape-4plus4-pp4-dpa4` (the deployment shape used in every run of this phase)
  - `exercised -> kf-decode-overlay` (the +8.0 % decode kernel overlay and its top-k switch)
  - `exercised -> mtp-depth` (K5 -> K3, +4.8 %)
  - `exercised -> best-stack-garble` (the real-acceptance reckoning at the end of the phase)
  - `exercised -> gap-analysis-vs-reference` (how the reproduction gap of our own stack was attributed to router R2)
- Sibling case nodes (same parent, named in the text, not edges): `case-dcp-decode-leg` (phase 4, before this),
  `case-best-stack-llr37` (composition of the final stack), `case-rejected-ledger` (neutral / rejected items),
  `case-open-items` (next plan at machine release), `case-teammate-campaigns` (where the kit came from).
- Component nodes named in the text: `index-share-for-mtp`, `custom-ar-garble`, `pp-comm-overlap`,
  `aiter-gemm-retune`, `decode-mem-fraction`, `concurrency-sweep`, `router-r2-decode-demand`, `sim-acceptance-waiver`.

## How to run

`items/command` shows the run wrapper, the reference site file (the teammate kit as reproduced, llr1) and each
one-variable delta in the order they were stacked, plus the per-run reads. Procedure as it was executed, with an
analysis step added in front; adapt the order to your model, the steps are a minimum aid, not a checklist to polish:

0. **Analyse before a costly run** (a new kernel overlay, a MTP depth change, a PP scheduling flag, a new shape). Do
   the cheap analysis in `## Open directions`: read the code path the knob reaches, search upstream issues/PRs, and
   read the traces / counters you already have. Spend the GPU hour when the run can tell named hypotheses apart (for
   example "decode verify graph binds" vs "prefill PP0 rate binds"); cheap one-knob runs inside a known stack need
   less ceremony.
1. **Pick the reference** = the best recipe you can obtain whole (kit + image recipe + site file). Here: the teammate's
   4+4 kit (PP4 x TP1 prefill on 4 GPUs of `<prefill-node>`, TP4/DP4-attention EAGLE decode on 4 GPUs of
   `<decode-node>`, router R2 on), image rebuilt from the same Dockerfile commit.
2. **Reproduce it** at its own point (C80, 3600 s AgentX, simulated acceptance 3.61). Accept when the score is within
   the noise band and qps, mean ISL, TTFT and TPOT match (llr1 37,392 vs 37,310; qps 2.557 vs 2.553; ISL 116.0k vs
   115.9k).
3. **Stack one variable per run** through role-scoped hooks of the kit (`PREFILL_EXTRA_ARGS`, `DECODE_EXTRA_ARGS`,
   `PREFILL_ENV_EXTRA`, `DECODE_ENV_EXTRA`, `DECODE_MOUNT_EXTRA`, `DECODE_CUSTOM_AR`); extra args are appended, so they
   win over the kit's values (last wins). A quick look at the logged `server_args` (and a per-rank "patched" line for
   runtime patches) catches the silent no-ops that voided runs here.
4. **Read the limiter after each kept step** (useful counters: decode step p50, decode KV usage, pre-allocation-wait
   fraction, decode running per rank, prefill PP0 batches/s, KV transfer p50/p90, TTFT p50/p90, mean ISL) and pick the
   next variable from it; the GPU busy % on both legs once per operating point is cheap and telling.
5. **Re-sweep concurrency** when the decode step or the KV pool changes (here after PP comm overlap, and after
   K3 + FP8 draft + GEMM + mem).
6. **Decision rule** (as applied): keep when the score gain exceeds the measured spread (~+-0.9 % at C80, +-1 % at
   C104) and qps / TTFT / TPOT move the same way; "neutral" inside the spread (kept only if it removes a known defect,
   e.g. the second GEMM csv left 0 untuned shapes); "rejected" when worse beyond the spread; a run that crashed or ran
   against a dead engine is "void" and is not averaged. Replicate the final stack (here 3 runs).
7. **Before publishing**, run a real-acceptance correctness gate on the final stack (not done inside this phase; the
   teammate's gate found the garble, see Watch out). This one is a correctness safeguard, not trivia.
8. **When the knobs stall.** In stage 5-6 most one-knob changes landed inside the ~1 % band (llr28, llr31, llr34-36,
   llr41, llr50, llr52). After a few such runs in a row, step back: re-read the binding stage and consider a
   structural option from `## Open directions`; keep some budget for exploratory runs. The GLM-5.2 order above is a
   prior, not a rule.

## Result

All scores: InferenceX AgentX agentic-coding replay, 3600 s, 10 warm-up requests per lane, one fresh deployment per
point, **simulated MTP acceptance (3.61 at K5, 2.99 at K3), no correctness claim**; score = total tok/s per GPU over 8
GPUs (4 prefill + 4 decode), cached input included. Evidence class: experiment (own runs) unless marked. Single runs
unless a replicate is listed. Run ids: `llrN` = the N-th run of this reproduction campaign; `r` / `r2` = replicates.

**Noise band.** C80: about +-0.9 % (3 runs each of the llr14 and llr21 configs; llr14 vs its replicate differed by
1.6 %). C96 stack: 47,843 / 47,950 (+-0.1 %). C104 stack: 48,713 / 48,103 / 47,795 (mean 48,204, +-1 %).

### Stage 1: reproduce the kit (10-23, C80, K5)

| run | change | reference | score | qps | ISL mean | TTFT p50/p90 s | TPOT ms | status |
|---|---|---|---|---|---|---|---|---|
| teammate (second-hand) | 4+4 kit, other node pair | - | 37,310 | 2.553 | 115.9k | 3.75 / 10.83 | ~20.3 (ITL) | target |
| llr1 | same kit + same image recipe, our nodes | teammate | 37,392 (+0.2 %) | 2.557 | 116.0k | 3.54 / 10.14 | 20.5 | base |
| llr2 | decode mem 0.92 -> 0.95 | llr1 | 35,997 (-3.7 %) | 2.619 | 109.1k | 3.05 / 6.51 | 19.7 | neutral/ambiguous: qps +2.4 %, TTFT p90 -36 %, mean ISL -6 % |
| llr3 | `index_share_for_mtp_iteration` true, both legs | llr1 | 37,743 (+0.9 %) | 2.574 | 116.4k | 3.68 / 9.76 | 19.8 | kept (TPOT -3.4 %) |
| llr4 | decode detokenizer workers 4 | llr3 | 37,601 (-0.4 %) | 2.568 | 116.2k | 3.73 / 10.68 | 19.8 | neutral (not kept; inside C80 noise) |

Gap attribution before the reproduction (own stack ppda1 34,288 vs 37,310): equal TPOT, prefill and KV transfer; the
extra TTFT was decode pre-allocation wait per DP rank; router R2 (`--decode-input-demand`) closed most of it (ppda3
36,543). See `gap-analysis-vs-reference`.

### Stage 2: decode kernels and the top-k path (10-24, C80, K5)

| run | change | reference | score | qps | TPOT ms | decode step p50 ms | status |
|---|---|---|---|---|---|---|---|
| llr5 | kernel overlay on decode (sparse MLA, indexer logits, MoE) | llr3 | 40,777 (+8.0 %) | 2.707 | 16.5 | 70.1 -> 55.3 | kept |
| llr6 | decode custom all-reduce on | llr5 | 40,937 (+0.4 %) | 2.721 | 15.7 | 52.9 | kept (later: garble contributor) |
| llr7 | decode `SGLANG_OPT_USE_TOPK_V2=false` (overlay top-k engages) | llr6 | 41,679 (+1.8 %) | 2.744 | 15.4 | 50.5 | kept |
| llr8 | decode mem 0.95 (with overlay + custom AR) | llr7 | - | - | - | - | void: HSA out of resources ~7 min into profiling; 2.22 GB free after capture (llr7 10.46 GB) |

llr3 -> llr7: +10.4 % score, +6.6 % qps, TPOT 19.8 -> 15.4 ms, with a 3.6 % longer mean ISL. Limiter read at llr7:
decode GPUs 99-100 % busy (rocm-smi, llr5 and llr7r), step p50 50.5 ms at ~10.5 running per rank, decode KV usage mean 0.79; as the decode got
faster, running per rank fell 13.0 -> 10.5 and the upstream queues grew (prefill pending tokens mean 148k -> 367k, llr3 -> llr7; the pack-up README's 289k is the llr5 reading).

### Stage 3: serving knobs and prefill PP serialization (10-24..25, C80, K5)

| run | change | reference | score | status |
|---|---|---|---|---|
| llr7r | replicate with torch profile and probes | llr7 | 38,935 | perturbed (trace save stalled each PP stage ~45 s); used for the trace report only |
| llr9c | decode graph capture list of 11 sizes | llr7 | 37,990 (-8.9 %) | rejected (step 50.5 -> 60.1 ms, padding) |
| llr10 | decode mem 0.93 | llr7 | 41,453 (-0.5 %) | neutral, kept as base (TTFT p90 -8 %); later not robust |
| llr11 | prefill `--pp-async-batch-depth 1` | llr10 | 42,506 (+2.5 %) | kept (prefill PP0 1.74 -> 1.99 batch/s); later: also exposes the chunk-KV race (second-hand) |
| llr12 | decode radix cache + router session affinity both | llr11 | 40,814 (-4.0 %) | rejected (DP-rank imbalance 12.5/13.0/8.3/10.4 running) |
| llr13 | decode `--stream-interval 30` | llr11 | 42,892 (+0.9 %) | neutral, kept |
| llr14 (+ r, llr19) | decode `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8` | llr13 | 43,043 / 42,366 / 42,659, mean 42,689 | neutral, kept |
| llr15 | `--pp-async-batch-depth 2` | llr14 | 42,411 (-1.5 %) | rejected |
| llr16 | prefill HiCache io direct | llr14 | stopped (prefill PP0 0.21 batch/s) | rejected |
| llr17 / llr17b | prefill chunk 8192 -> 4096 | llr14 | void (decode OOM at mem 0.93) / 42,225 at mem 0.92 | rejected |
| llr18 | decode graph off (diagnostic) | llr14 | start-up crash in eager draft_extend top-k | failed |
| llr20b | prefill `SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM=1` | llr14 | AssertionError with prefill MTP | failed |
| llr21 (+ r, llr22) | prefill `SGLANG_PP_COMM_OVERLAP=1` | llr14 mean 42,689 | 42,983 / 43,716 / 43,497, mean 43,399 (+1.7 %) | kept (TTFT p90 9.0-10.1 -> 6.6-7.2 s); later: main garble cause |

llr22 was meant to test a fused-indexer flag; the flag was a no-op on this image (patch target module absent), so it
counts as a third llr21 run.

### Stage 4: concurrency (10-25..26, K5)

| run | point | score | qps | TTFT p50/p90 s | decode KV usage | prealloc-wait frac | decode step p50 ms | status |
|---|---|---|---|---|---|---|---|---|
| llr21r | C80 | 43,716 (config mean 43,399) | 2.875 | 2.99 / 6.62 | 0.75 | 0.11 | 52.5 | reference |
| llr23 | C88 | 44,233 (+1.9 % vs mean) | 2.931 | 4.09 / 11.96 | 0.85 | 0.35 | 53.3 | kept |
| llr24 | C96 | 44,432 (+0.45 %) | 2.941 | 5.51 / 16.27 | 0.90 | 0.59 | 55.3 | kept (base for stage 5) |

Limiter read at C96 (llr24): decode GPUs 100 % (min 98), VRAM 286-288 of 288 GiB; prefill GPUs 61-81 %. Concurrency
+20 % gave +2.3 % req/s; the extra requests waited for decode KV. Classified decode-bound (compute and KV capacity);
whether KV capacity limits throughput or only accompanies it is inference.

### Stage 5: shrink the decode step and grow the KV pool (10-26..27, C96)

| run | change | reference | score | qps | TPOT ms | step p50 ms | status |
|---|---|---|---|---|---|---|---|
| llr25 | decode per-rank graph cap 64 -> 80 (K5) | llr24 | - | - | - | - | failed (HSA out of resources; 5.85 GB free after capture) |
| llr26 | MTP draft MoE online FP8 (K5) | llr24 | 45,066 (+1.4 %) | 2.963 | 17.2 | 54.2 | kept |
| llr27 | MTP K3 (EAGLE 3/1/4, sim 2.99) | llr24 | 46,565 (+4.8 %) | 3.041 | 15.4 | 44.6 | kept (rests on simulated acceptance) |
| llr28 | MLA bmm per-M configs (external PR table) | llr24 | 44,847 (+0.9 %) | 2.957 | 17.8 | 55.4 | neutral, not carried |
| llr29 | K3 + draft FP8 | llr27 | 47,014 (+1.0 %) | 3.063 | 14.9 | 43.3 | kept |
| llr31 | K3 + graph cap 80 | llr27 | 46,406 (-0.3 %) | 3.041 | 15.4 | 44.3 | neutral (per-rank running p90 18; cap never binds) |
| llr32 | aiter BF16 tuned GEMM csv #1 (75 shapes) | llr29 | 47,447 (+0.9 %) | 3.104 | 14.7 | 42.1 | kept |
| llr33 | decode mem 0.93 -> 0.95 | llr32 | 47,957 (+1.1 %) | 3.114 | 14.8 | 42.75 | kept (KV tokens 2.92 M -> 3.04 M, prealloc-wait 0.44 -> 0.36) |
| llr34 | draft MXFP4 instead of FP8 | llr32 | 47,282 (-0.3 %) | 3.090 | 14.7 | 42.4 | neutral (FP8 kept) |
| llr35 / llr35r | aiter BF16 GEMM csv #2 (49 FP8-draft shapes) | llr33 | 47,843 / 47,950 (mean 47,897) | 3.125 / 3.126 | 14.8 / 14.7 | 42.3 | neutral, kept (0 untuned BF16 GEMMs left) |
| llr36 | decode mem 0.95 -> 0.96 | llr35 | 47,861 (+0.04 %) | 3.111 | 14.7 | 42.4 | neutral |

Decode step p50 55.3 (llr24) -> 42.3 ms (llr35r): K3 -10.7, draft FP8 -1.3, GEMM retune -1.2 ms (per-run deltas).
llr24 -> llr35 mean: +7.8 %. K3 also freed decode memory (verify graph 10.5 -> 7.5 GB, 13.5 GB free after capture),
and mem 0.95 then ran (llr33) where llr8 had aborted at K5; that the freed memory is the reason is inference.

### Stage 6: concurrency again, final replicates, tail (10-27..28)

| run | change | reference | score | status |
|---|---|---|---|---|
| llr37 / llr37r / llr37r2 | C96 -> C104 | C96 mean 47,897 | 48,713 / 48,103 / 47,795, **mean 48,204** | kept, best stack |
| llr38 | prefill chunk 8192 -> 16384 (C96) | 47,897 | 46,862 (-2.2 %) | rejected |
| llr39 | C112 | C104 | 45,668 (-6.3 % vs llr37) | rejected (decode KV 0.95, prealloc-wait 0.90) |
| llr43 | C108 | C104 mean 48,408 | 47,322 (-2.2 %) | rejected; peak C104 |
| llr40 | decode `--enable-dp-lm-head` | 48,408 | 46,898 (-3.1 %) | rejected |
| llr41 | decode `--enable-dp-attention-local-control-broadcast` | 48,408 | 48,027 (-0.8 %) | neutral |
| llr42 | overlay fused decode indexer, live this time | 48,408 | 47,674 (-1.5 %) | not kept (step 43.1 ms) |
| llr50 | decode `ROCM_QUICK_REDUCE_QUANTIZATION=INT4` | 48,204 | 48,010 (-0.4 %) | neutral |
| llr51 | decode mem 0.95 -> 0.96 at C104 | 48,204 | 48,806 (+1.2 %) | open (qps flat 3.208, ISL +1.5 %; not replicated) |
| llr52 | decode DP controller blocking poll | 48,204 | 47,402 (-1.7 %) | neutral |

llr37 accounting: 48,713 tok/s/GPU at qps 3.209, TTFT p50/p90 6.0 / 15.0 s, TPOT 15.0 ms, decode KV usage 0.92,
prealloc-wait 0.58.

### Stage 7: the garble reckoning (10-27..28)

A teammate's real-acceptance probes on the llr35 stack found garbled output (probe 10/200; long-context needle 13/64 at
16k, 2/16 at 86k); his bisect pointed mainly at prefill `SGLANG_PP_COMM_OVERLAP=1`, with decode custom all-reduce adding
short-prompt garbling (second-hand). We measured the cost of removing them (simulated acceptance; correctness of these
runs not itself gated):

| run | settings | conc | score | qps | TTFT p50 s | 1800-s transfer timeouts |
|---|---|---|---|---|---|---|
| llr37 / llr37r | both on (best stack) | C104 | 48,713 / 48,103 | 3.209 / 3.213 | 6.0 | 3 / 4 |
| llr44 | overlap off | C104 | 41,457 (-14.4 % vs 48,408) | 2.853 | 9.2 | 12 |
| llr45 / llr45r | overlap off + custom AR off | C104 | 42,186 / 37,919 | 2.896 / 2.639 | 7.6 / 11.3 | 14 / 17 |
| llr46 | both off | C96 | 42,543 | 2.831 | 5.9 | 5 |
| llr48 | both off | C88 | 44,245 | 2.947 | 4.8 | 1 |
| llr47 | both off | C112 | 39,475 | 2.744 | 11.8 | 21 |

The garble-free settings are prefill-bound (prefill PP0 1.5-1.7 batches/s vs 1.93) and unstable run-to-run at C104;
their peak moved down to <= C88.

Later teammate result (second-hand, 10-27..28, other node pair, not re-run by us): the bisect continued and found that
`SGLANG_PP_COMM_OVERLAP=1` and `--pp-async-batch-depth 1` **each** break prompts longer than one prefill chunk, even at
concurrency 1. The teammate's diagnosis: under PP a non-final chunk's KV was handed to Mooncake (which reads device
memory outside the compute stream) before the stage had finished computing it; the wait event existed only for the
non-PP overlap schedule. A PP chunk-wait patch ("v3", records an event on the forward stream before a middle chunk is
sent) made the **full** llr35 stack (HiCache, PP comm overlap, async depth 1, custom all-reduce, all decode options)
pass his gates (1319-question probe 0.972 with 0 garbled, vs 0.945 / 10 garbled on 200 questions without the patch;
needle 64/64 at 16k, 16/16 at ~100k), and llr37 + v3 scored 48,360 at C104 in one teammate run on another node pair (our 48,408 C104 mean of 2 is without v3; no same-node A/B, so the v3 cost is not isolated). The teammate
also inferred (not separately proven) that the short-prompt garbling first attributed to custom all-reduce was the same
race seen by chance in a 200-question sample. So the large "cost of correctness" measured above was the cost of turning the
settings off, not of a correct stack. See `best-stack-garble` and `pp-comm-overlap`.

### Net

| span | from | to | delta (computed from the two numbers) |
|---|---|---|---|
| kit reproduction -> C80 stack | llr1 37,392 | llr21 mean 43,399 | +16.1 % |
| C80 -> C96 | llr21 mean 43,399 | llr24 44,432 | +2.4 % |
| C96 -> K3/FP8/GEMM/mem stack | llr24 44,432 | llr35 mean 47,897 | +7.8 % |
| -> C104 | 47,897 | llr37 mean 48,204 | +0.6 % (best single +1.7 %) |
| whole phase | llr1 37,392 | 48,204 | +28.9 % |
| vs the teammate's kit | 37,310 | 48,713 (best single) | +30.6 % |

Campaign context (weekly report, 10-19..10-27): the cross-node week-start best was 25,524 (g3x1 = our earlier
DPA decode config, 10-21) and the week ended at 48,713 (llr37 single run, 10-27), about 1.9x; same-node week-start best
23,771 (C48). All of these use simulated acceptance.

Largest single steps: kernel overlay +8.0 %, MTP K3 +4.8 %, pp-async depth 1 +2.5 %. Run ids llr1-llr53 plus replicates
over six days; failed, void or stopped runs: llr8, llr16, llr17, llr18, llr20 / llr20b, llr25 (llr30, llr49, llr48r
cancelled; llr53, llr51r not run at machine release).

## Environment

- Two nodes, 8 x MI355X (gfx950, 288 GiB) each; one 4-GPU quad per node (GPU4-7), `<prefill-node>` -> `<decode-node>`
  cross-node, 8 RDMA NIC rails per node (400 Gb/s each, rail-isolated), RoCEv2 GID index 1.
- `${IMAGE}` = SGLang v0.5.22-based ROCm image + local patches, rebuilt from Infera commit fdbafb60
  `deploy/docker/Dockerfile.sglang`; reported SGLang 0.5.22.dev20261018+g8dee3f6bdb; ROCm 7.2; Mooncake faae8dd4 +
  RDMA diffs; infera Rust router.
- Model GLM-5.2-MXFP4 (MoE, DSA sparse attention, NextN MTP draft), FP8 E4M3 KV.
- Benchmark InferenceX 918524ff AgentX, 3600 s; runs on node-local `${WORK}` after a shared-filesystem quota hit.
- Details: `items/env/environment.md`.

## Watch out

- **Simulated acceptance is not correctness.** Every score forces MTP acceptance (3.61 / 2.99). Real acceptance on a
  single-server tuning node (greedy): K5 2.81 / K3 2.61 (AgentX-style synthetic prompts), K5 3.92 / K3 3.24 (real coding
  prompts). The K3 gain
  (+4.8 %) rests on the simulated values.
- **The 48.2k stack as run is not output-correct** (second-hand detection, 10-27). The first bisect named PP comm
  overlap (+1.7 %) and decode custom AR (+0.4 %); the later bisect also named prefill `--pp-async-batch-depth 1`
  (+2.5 %), and a chunk-wait patch fixed the stack with all of them kept (second-hand, see Stage 7). Two kept steps
  that only reorder CPU/GPU work (async depth, comm overlap) exposed a missing GPU -> transfer ordering (teammate's
  code read + experiments, second-hand). The
  performance-first ordering (user directive 10-24: custom AR on, correctness later) let the defect ride along from
  llr11 (10-24) to the detection on 10-27. Gate correctness on the reproduced base and again after each kept step that
  touches communication, scheduling depth or synchronization, with prompts longer than one prefill chunk.
- **A setting's value depends on the operating point.** PP comm overlap gave +1.7 % at C80 but removing it cost -14.4 %
  at C104; decode mem 0.95 aborted at K5 (llr8) and ran at K3 (llr33); mem 0.93 survived several runs then aborted at
  heavier load (llr17).
- **Mix drift.** Closed-loop AgentX mean ISL varied up to 6 % between runs (llr2) and within a run (~100k -> 147-169k);
  llr2 lost 3.7 % score while qps rose 2.4 %. Read qps, ISL and TTFT/TPOT with every score.
- **Small knobs sit inside noise** (stream-interval, CLIP estimation, second GEMM csv, local control broadcast, INT4
  quick reduce): they were kept or dropped on single runs; their individual contribution is not established.
- **Profiling perturbs** (llr7r 38,935 vs 41,679) and failed diagnostics cost runs (eager decode crash, rocprofv3
  attach wrote nothing): budget for them.
- **A patch that never loads is a silent no-op** (llr22: overlay target module path absent on this image). Require a
  per-rank "patched" log line before scoring.
- **Supervision.** llr8's client ran 55 min against a dead decode because the patrol grepped only the last 5000 log
  lines; a node-side guard that stops the client when the decode stops batching was added afterwards. A shared
  filesystem quota hit lost llr21's result JSON (score recomputed from the per-request log).
- **Kit decode flags and correctness.** On a single-server tuning node, the kit's decode flags
  `--enable-fused-qk-norm-rope --enable-aiter-allreduce-fusion` together with custom all-reduce gave garbage output;
  without them and with `--disable-custom-all-reduce` the output was sane. Which flag is responsible was not isolated;
  every e2e run here carried these flags.
- Many kit knobs were inherited and never isolated on this shape (SPF, write_back, HiCache size, layer partition,
  tokenizer workers, the kit's fused-qk-norm-rope / allreduce-fusion flags).
- Open at machine release (10-28): llr51 replicate, prefill mem 0.91, bucketed prefill GEMM retune, verify-graph trace;
  see `case-open-items`.

## Open directions

GLM-5.2 results here are priors, not rules.
- **Not tried / not isolated in this phase:** llr51 (decode mem 0.96 at C104, +1.2 %) unreplicated; prefill mem 0.91,
  bucketed prefill GEMM retune and a verify-graph interior trace not run at machine release; the small knobs kept on
  single runs (stream-interval, CLIP estimation, GEMM csv #2); the inherited kit knobs (SPF, write_back, HiCache size,
  layer partition, fused-qk-norm-rope / allreduce-fusion); decode radix without router session affinity (llr12 tested
  both together); `SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM=1` without prefill MTP; llr2's mem 0.95 (qps +2.4 %, score
  -3.7 %) never re-read; why PP comm overlap gained +1.7 % at C80 but cost -14.4 % at C104; own replicates of llr37 + v3.
- **Could flip on another model / hardware (inference):** K3 > K5 rests on simulated acceptance (2.99 vs 3.61); real
  coding-prompt acceptance K5 3.92 / K3 3.24 may reorder them. The +8.0 % overlay is GLM DSA on gfx950. Peak C104 and
  the memory steps depend on KV per token and verify-graph memory (K3 freed 3 GB). PP flags pay only while prefill PP
  serialization binds.
- **If the stack stalls (several runs inside ~1 %):** consider structural moves rather than more knobs:
  `shape-pd-ratio-instances` (P:D > 1, DEP decode; untested here), `decode-dpa-vs-dcp` (phase 4 kept DPA4),
  `context-resend-decode-radix`, `async-cpu-tier`, `prefill-kv-capacity`, `hicache-evict-headroom`.
- **Cheap analysis before a costly run on a new model.** Code (LSP/serena): the knob's consumer and dispatch, e.g.
  which top-k kernel runs under `SGLANG_OPT_USE_TOPK_V2` (llr7's +1.8 % came from engaging the overlay path), the
  fused-indexer gate (rows <= 48 served by the built-in gfx950 kernel), `disaggregation/prefill.py` PP consensus
  before KV release (prefill.py:1029 -> 1199; inference for the size-independent ~1.5 s transfer), the DP controller
  recv loop (`data_parallel_controller.py:906`; llr52 blocking poll neutral). Upstream: search issues/PRs for the knob
  (GLM-5.2: Infera PR #209 (ATOM recipe analysis, second-hand) MLA bmm tables, 1.2-2.9x microbench but neutral e2e in llr28; Infera #188 router R2, which
  closed most of the reproduction gap). Metrics on hand: decode step p50, prealloc-wait, decode KV usage, prefill PP0
  batches/s, GPU busy per leg, "not found tuned config" GEMM lines. If the op is off the binding leg's critical path
  (fused indexer: faster op, -1.5 % e2e), the run is likely unnecessary (inference); if it is a large share of the
  binding step, the A/B is decisive.

## Mechanism (evidenced)

- Decode step anatomy at llr7 (torch trace): step p50 50.93 ms, verify graph ends <= 42.3 ms after launch, draft
  4.12 ms; GPUs 99-100 % busy; interior of the verify graph not recorded. That the step is GPU-bound inside the verify graph was the trace report's
  inference; the kernel overlay (+8.0 %, step 70.1 -> 55.3 ms) and K3 (step -10.7 ms) then confirmed by experiment that
  shrinking the verify path moved the score.
- Prefill PP stages 71-76 % busy (llr7) with 88-101 ms inter-step gaps; the gaps being a serial CPU handshake is
  inference from trace ordering. pp-async depth 1 and PP comm overlap both raised prefill PP0 batches/s.
- KV transfer latency (~1.5 s at C80) did not depend on transfer size; the PP-consensus explanation is inference.
- Why removing PP comm overlap costs much more at C104 than it gained at C80: not measured.

## Sources

- Pack-ups llrepro-pp4-dpa4 (2026-10-24), llrepro-kf-ar-topk (10-24), llrepro-atomdyn-tune (10-25),
  llrepro-ppcomm-c88 (10-25), llrepro-c96-bottleneck (10-26), llrepro-k3-mtp (10-26), llrepro-k3-fp8-gemm-mem (10-27),
  llrepro-c104-conc (10-27), llrepro-garblefree-sweep (10-28), llrepro-c104-tail (10-28): READMEs and site files.
- Optimization ledger (OPT_LEDGER), sections A, A2, F (10-28).
- Weekly report 10-19..10-26, "Main results".
- Teammate notes (second-hand): 4+4 kit numbers, garble detection and bisect, chunk-wait patch v3.
