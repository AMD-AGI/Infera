# KF campaign: DSA indexer logits + top-2048 (gluon paged-MQA logits + sgl-kernel top-k, MTP verify rows)

## Purpose

A complete KernelForge (KF) campaign result for the DSA top-k indexer of GLM-5.2-MXFP4 decode on MI355X (gfx950):
the computation inside SGLang `Indexer._get_topk_paged` for TARGET_VERIFY rows of the decode leg — paged MQA logits
over the fp8 index-K cache (aiter gluon kernel `_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle`) followed by an
exact top-2048 selection with page-to-slot transform (sgl-kernel `fast_topk_transform_fused`). It runs 21 times per
TARGET_VERIFY (the other layers reuse the top-k via `index_share_for_mtp_iteration`) plus once per DRAFT_EXTEND, and
the phase-2 decode workset ranked it at **12.4 %** of the distribution-weighted decode iteration — the only decode op
whose cost grows with context (`handoff:workset-glm52-decode`).

The chain covered: workset -> KF task (production code copied, pristine == production proven) -> score-based gate
calibrated by perturbation -> 16 iteration slots, 9 kept, best iter 15 = **3.153x** on the KF driver
(0.4665 -> 0.1352 ms, exact top-k) -> kernel A/B in the serving image (2.77-3.65x, identical sets) -> overlay
integration with mode/layout gates -> e2e as part of a three-kernel bundle (TPOT -24 %) -> engagement read-out that
showed the indexer ran the KF path only at rows 60-120 -> comparison with newer upstream (top-k v2) and the
hazards recorded for an upstream PR.

Transferability: [arch:DSA] [arch:MTP] for the kernel content (paged fp8 MQA logits + exact top-k over long
contexts, several verify rows per request sharing one KV history); [agnostic] for gate calibration of selection
operators, the dispatch-path check before choosing cases, the engagement check and the approximate-selector hazards.

Takeaway for a new model: the KF kernel was genuinely fast and exact on its cases (logits ~3x vs the aiter kernel,
selector level with or better than every sglang top-k), but its in-model value was capped by **where the serving
code sent the rows**: rows <= 48 (88-93 % of the served decode samples) go to a different fused indexer, so the
campaign's tuned range (rows 48-84) and the served range barely overlapped. Read the dispatch code and the served
batch histogram first, then choose the cases.

## How to run

The campaign recipe in the order it was done (commands: `items/command`; task files: `items/code/task/`; the best
kernel's diff vs pristine: `items/code/indexer.kf-iter15-c2cacf5f.forge.patch`).

1. **Cheap analysis before any GPU time** (code read, no run):
   - Follow the call path in the deployed sglang version: `dsa_indexer.py` `Indexer.forward_cuda` -> gfx950 fused
     decode indexer gate (`hip_gfx950/fused_decode.py` `MAX_ROWS = 48` in v0.5.21) -> else `_get_topk_paged` ->
     `aiter_paged_mqa_logits` (`kernels/ops/attention/dsa/paged_mqa_logits.py` -> aiter
     `deepgemm_fp8_paged_mqa_logits(Preshuffle=True, KVBlockSize=64)`, grid rows x SplitKV, SplitKV = 10) ->
     `_mask_init_and_local_tokens` (no-op for GLM-5.2) -> `metadata.topk_transform` -> `dsa_topk_backend.py`
     (sgl-kernel v1, or `topk_transform_paged_v2` when `SGLANG_OPT_USE_TOPK_V2=true`, the image default).
   - Map rows to paths: rows = 6 x per-rank batch. With MAX_ROWS = 48, a DECODE / TARGET_VERIFY batch <= 8 never reaches this kernel
     (DRAFT_EXTEND calls still do, and stay on the original behind the mode gate).
     The program.md noted it for bs8 ("a different op boundary"), but the served batch histogram was not compared
     with the case set until after the e2e run.
   - Search upstream for overlapping work (`gh search prs --repo sgl-project/sglang paged_mqa_logits`, aiter
     `pa_mqa_logits`, top-k v2) and decide which incumbent to beat.
2. **Build the task dir** (`items/code/task/`): `dsa_indexer_kernel.py` = verbatim copies of the gluon logits kernel
   + host wrapper (reduced to this path) + the sglang glue; public entry
   `dsa_indexer_topk_paged(q_fp8, kv_cache_fp8, weights, seqlens_expanded, real_page_table, page_table_1, cu_seqlens_q, index_topk=2048)`.
   Prove pristine == production first-hand: logits bitwise equal to the image's `aiter_paged_mqa_logits` over every
   row's [0, L); top-k sets equal to `fast_topk_transform_fused` (bs10, bs12) (`items/code/task/VALIDATION.md` §1).
   - Shapes per rank: q fp8 [rows,32,128], weights fp32 [rows,32], index-K cache uint8 [34,787 pages, 64 x 132]
     (64 x 128 fp8 K in aiter's MFMA-16x16 preshuffled layout + 64 fp32 ue8m0 scales, written by the production
     writer `indexer_k_quant_and_cache(..., "ue8m0", preshuffle=True)`), seqlens L+1..L+6 per request, page tables
     row-expanded and as wide as the decode CUDA graph's tables (context 1,048,576 + 75), logits fp32
     [rows, 1,048,704], output int32 [rows, 2048] physical slots, -1 padded.
   - Cases: rows = 6 x bs_graph, bs_graph 8/10/12/14 with P = 2.0 / 42.3 / 48.7 / 6.9 % (workset batch model);
     **scored T60_bs10 + T72_bs12 (91 % of the mass)**; T48_bs8 / T84_bs14 timed, unscored, must stay correct;
     contexts from the workset blobs (heterogeneous lognormal, bs12 mean 181 K, max 433 K).
   - Timing: KF's `graph_harness.py` (CUDA-graph replay, capture-validity guard), 4 calls per replay over 4 distinct
     index-K pools of 294 MB each (> 256 MB MALL); per-call ms.
   - Anchor before launching: with uniform contexts at the profiled ISLs the driver gives 272 / 342 / 340 / 338 us
     (bs 8/10/12/14) vs in-model 280 / 337 / 334 / 340 us (per-call anchor = verify-phase indexer time / 21 calls).
3. **Calibrate the gate for a selection operator.** Index sets are not SNR-comparable, so the driver computes fp32
   reference scores `sum_h relu(q.K) w` from the dequantized cache, requires per-row validity (exactly min(L, 2048)
   non-negative unique slots within the first L tokens), and compares the reference scores at the returned tokens
   with the true top-2048 scores; any invalid row -> -100 dB. Perturbation calibration (bs12): noise 1e-2 sigma ->
   68 dB / recall 0.990; bf16 scores -> 74 dB / 0.995; noise 1e-1 sigma -> 38 dB / 0.905; drop best 100 -> 26 dB;
   random -> -0.2 dB. A 30 dB gate admits recall ~0.85 -> **gate 60 dB** (pristine 100-155 dB, recall >= 0.99996).
4. **program.md** (`items/code/task/program.md`): objective + share, production call path with file:line, shapes,
   pristine baseline + breakdown (bs10 logits 274 + top-k 86 us; bs12 308 + 174 us), correctness and its
   calibration, rules (keep the signature and cache layout, the top-k may be replaced in-file, do not edit driver /
   harness / data, no caching across calls), labelled assumptions (`SGLANG_OPT_USE_TOPK_V2=false` from the PD
   recipe; context 1,048,576; random K/q, not production activations).
5. **Launch** (`campaign.env`: `KERNEL_FILE=dsa_indexer_kernel.py`, `FELLOW=triton-fellow`, `SNR=60.0`,
   `TARGET_FUNCTIONS=dsa_indexer_topk_paged,aiter_paged_mqa_logits,deepgemm_fp8_paged_mqa_logits,_compile_deepgemm_fp8_paged_mqa_logits,_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle,topk_transform_fused,_sum_combine`):
   one GPU, campaign dir = own git repo on shared storage, `--resume` after interruptions (stash a dirty tree
   first), explicit `--model`, `--gpu-target gfx950`.
6. **Read the result**: `forge_experiments/best_result.json`, `experience.jsonl` (per-iteration diff summary +
   lesson), `best/iter_NNN/{forge.patch, benchmark.json, validation.txt}`; per-case times, not only the mean.
7. **Re-measure in the serving image** (`items/code/integration/kbench.py`): the same sglang entry points timed with
   the overlay's `FORCE_ORIG` toggle in one process, CUDA graph, workset cases; check identical top-k sets.
8. **Integrate** (`items/code/integration/overlay_indexer_gate.py`): wrap `aiter_paged_mqa_logits` and
   `DSATopKBackend.topk_transform`; gate on TARGET_VERIFY (recorded by a wrapper on `Indexer._get_topk_paged`),
   rows <= 128, preshuffle + page 64, `page_table_1.shape[0] == rows`, sgl-kernel PAGED method with v2 off;
   fallback on exception; one live CHECK (logits maxabs/exact, per-row set equality) on the first eager warm-up.
9. **e2e A/B, one variable** (overlay mount + switch on the decode leg; dryrun token diff = exactly that), crossed
   over two nodes; then the **engagement read-out** (`-> KF` / `-> orig` per row count) against the served per-rank
   batch histogram. Decision rule: keep if TPOT improves beyond the run-to-run spread AND the log shows the kernel
   engaged on the shapes that carry the time; otherwise treat the gain as unattributed.

## Result

Status: **kept** (integrated in the DPA decode overlay as part of the KF bundle). Best kernel = iter 15 (commit
c2cacf5f), 3.153x on the KF driver, 2.77-3.65x in the serving image with identical top-k sets; bundle e2e TPOT -24 %;
in-model the indexer ran the KF path only at rows 60-120. Machine-readable: `items/result/summary.json`.

### Campaign (KF score = unweighted mean over the scored cases T60/T72 of pristine/candidate ratios, min of 3 measurements; raw ms = KF wall-time diagnostic; CUDA graph, KF driver)

| iter | speedup | raw mean ms | plan (KF) | lesson (KF) |
|---|---|---|---|---|
| 2 | 1.111845 | 0.4170 | finer KV split granularity to balance the logits kernel's makespan | SplitKV x32 cuts phase-1 makespan imbalance |
| 5 | 1.422802 | 0.3395 | swizzle phase-1 program ids per XCD for L2 reuse, coarser KV split | XCD-local pid swizzle |
| 6 | 1.566604 | 0.2899 | row-chunk the top-k op, hoist the K scale past the head reduction | balanced row-chunking + ue8m0 scale hoist |
| 8 | 1.746958 | 0.2596 | decouple waves-per-EU hint from SplitKV, raise it to 4 | unpinning occupancy, bitwise-free |
| 9 | 1.960605 | 0.2177 | replace the compiled top-k with a one-pass sampled-threshold Triton radix selector | in-file selector replaces sgl-kernel top-k |
| 10 | 2.047365 | 0.2065 | spread top-k row counters, fold init kernel, single packed cumsum | counter cacheline spreading -5 % top-k |
| 13 | 2.185337 | 0.1960 | full-rate gfx950 fp8 32x32x64 MFMA tiles with single-instruction relu | scaled-fp8 MFMA tiles: phase 1 faster |
| 14 | 2.478952 | 0.1734 | 16-bit threshold search + scan-free register-resident Gluon candidate collect | phase 2 -29 us |
| **15** | **3.153284** | **0.1352** | sibling-pair fused phase-1 kernel sharing K loads, longest-group-first dispatch, SplitKV 64 | logits 125 -> 90 us |

Iteration slots 1-16: 9 KEEP, 0 REVERT, 2 orchestration errors (12: specialist infrastructure failed; 16: backend
exceeded the 1800 s timeout), 5 interrupted sessions (no result; reconciled as stale on resume). Started
2026-10-20 02:45Z, best at 2026-10-21 10:16Z; 8 of the 9 keeps came between 10-21 00:35Z and 10:16Z (two session
restarts in between); 10-20 03:05Z-20:00Z produced nothing (session interrupted). Per-iteration table: `items/result/iterations.csv`; KF's own records: `items/result/experience.jsonl`,
`items/result/benchmark.iter15.json`. Validation of the best: "Full suite: PASS SNR=100.0dB" (exact top-k scores).

### Kernel level (all sources in `items/result/kernel_measurements.md`)

| measurement | T48_bs8 | T60_bs10 | T72_bs12 | T84_bs14 | evidence |
|---|---|---|---|---|---|
| pristine, KF re-measured (ms) | 0.376974 | 0.363464 | 0.487415 | 0.471005 | experiment (KF) |
| iter 15 (ms) | 0.135592 | 0.134001 | 0.134852 | 0.137742 | experiment (KF) |
| ratio (derived) | 2.78x | 2.71x | 3.61x | 3.42x | derived |
| serving image, prod -> KF (ms) | 0.3777 -> 0.1339 | 0.3624 -> 0.1308 | 0.4896 -> 0.1340 | 0.4688 -> 0.1357 | experiment (kbench) |
| serving image speedup | 2.820x | 2.770x | 3.654x | 3.455x | experiment, identical sets in every row |

Against newer upstream (2026-10-29, v0.5.22 public image + aiter main 6fe1bfc `pa_mqa_logits`):

| rows | logits aiter main / KF (us) | top-k v1 / v2 (default) / KF (us) |
|---|---|---|
| 48 | 277 / 95 | 91 / 56 / 47 |
| 60 | 273 / 95 | 92 / 48 / 48 |
| 72 | 311 / 96 | 184 / 96 / 48 |
| 84 | 290 / 96 | 179 / 90 / 48 |

The logits kernel carries most of the remaining advantage over upstream; the selector beats the v2 default only
from 72 rows (2x).

### End to end (bundle: sparse MLA + indexer + MoE; same-node P4D4 DPA, AgentX C56, 3600 s, simulated acceptance 3.61)

| rounds | score tok/s/chip | TPOT mean ms | TPOT p90 ms | TTFT p50 s | status |
|---|---|---|---|---|---|
| KF off kfa1 A1/A2, kfa2 A1/A2 | 24,190 / 25,336 / 24,267 / 24,991 | 15.31 / 14.69 / 15.10 / 15.05 | 19.45 / 18.79 / 19.02 / 18.91 | 7.19 / 6.85 / 7.63 / 6.99 | reference |
| KF on kfb1 A1/A2, kfb2 A1/A2 | 25,529 / 25,763 / 25,850 / 26,180 | 11.29 / 11.19 / 11.33 / 11.34 | 12.84 / 12.82 / 12.95 / 13.02 | 8.65 / 8.37 / 8.53 / 8.20 | kept (bundle) |

TPOT mean -24 %, p90 -32 %, the same on both nodes (crossed). TTFT p50 +1.0..1.8 s with KF, cause not established.
(kfa/kfb = the KF-off / KF-on round labels; A1 fresh, A2 warm bench.)

**Engagement (what the indexer share of that gain can be):** in kfb2 the indexer logged `-> KF` only at rows 60,
72, 84, 96, 108, 120; at rows 6-48 only `-> orig` lines appear. Those logged calls did reach the wrapper, so they are
not the fused path: they are calls the gate declined (the overlay logs one line per decision and row count; the
mode gate was in place, so most likely non-TARGET_VERIFY calls such as DRAFT_EXTEND - which mode is not recorded).
TARGET_VERIFY calls with <= 48 rows leave `Indexer.forward_cuda` for the gfx950 fused indexer before reaching the
wrapper and log nothing (code read). 132/144 exceed the 128-row cap. Per-rank decode batch: mean 5.38 (KF off) / 4.60 (KF on); bs <= 8 in 88.3 % / 92.9 % of
samples; bs 9-18 in 11.6 % / 7.1 %. Per-kernel in-model attribution was never measured, so the indexer's part of
the -24 % is unknown; the shapes argue it is small (inference).

Second-hand: in another session's 4+4 cross-node C80 stack, llr3 -> llr7 (llr = that session's run labels) went
37,743 -> 41,679 tok/s/chip (+10.4 %), TPOT 19.8 -> 15.4 ms, with the KF bundle, decode custom all-reduce and
`SGLANG_OPT_USE_TOPK_V2=false` changed together and mean ISL +3.6 % (confounded). The bundle stayed in all later best
stacks of that session without an isolated paired baseline.

DCP decode (TP4 EP4 DP1, `--dcp-size 4`): this candidate is a no-op there (rows ~200-290 > 128-row cap, local
`topk_func` instead of `topk_transform`); separate task `handoff:kf-campaign-dcp-indexer`.

Upstream: the candidate was not upstreamed as of the last tracking record ("not started", late 10-2026); the
recorded direction (10-30) was an sglang in-tree PR first, although aiter `pa_mqa_logits.py` is the natural home
for the logits kernel.

All numbers above are GLM-5.2-MXFP4 shapes on MI355X with this deployment's batch and context mix; they are not
transferable as values to another model - only the method and the hazards are.

Noise: KF scores 3 measurements (3.170 / 3.177 / 3.153 -> min); pristine run-to-run 0.08 % on median_ms; e2e 4
rounds per arm on two nodes, ~3 % node-to-node spread seen elsewhere in this work.

## Environment

See `items/env/environment.md`. Campaign: 1 x MI355X (gfx950), public image
`lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261011` (sglang 11bfd868, aiter e7d2453, triton 3.7.0, torch
2.9.1+rocm7.2), KernelForge f107746, triton-fellow. Kernel A/B and e2e: ${IMAGE} (SGLang v0.5.22-based ROCm image
+ local patches; aiter 2bb549102, triton 3.7.0), ${MODEL_DIR} = GLM-5.2-MXFP4, decode TP4 DPA4 EAGLE 5/1/6.

## Watch out

1. **Served rows vs tuned rows.** DECODE / TARGET_VERIFY calls with rows <= 48 never reach `_get_topk_paged` (gfx950 fused indexer, `MAX_ROWS = 48`;
   code read). The deployment ran bs <= 8 in 88-93 % of samples, so the KF path engaged at rows 60-120 only. The
   follow-up fused-indexer campaign (`handoff:kf-campaign-fused-indexer`) then targeted rows <= 48 and found the
   op too small to show in e2e. kbench at rows 48 times a path production does not take for those rows.
2. **GPU memory access fault outside TARGET_VERIFY.** An indexer-only server faulted right after
   `indexer_topk rows=82 -> KF` during a prefill-time batch: the KF top-k indexes `page_table_1` by row, which is
   row-expanded only in TARGET_VERIFY. Fixed with the mode gate + `page_table_1.shape[0] == rows`. An earlier all-KF
   server hung in `graph_variants.select`; same cause suspected, not proven.
3. **TOPK_V2 dependence.** The top-k hook engages only with `SGLANG_OPT_USE_TOPK_V2=false` (the PD recipe's setting);
   the image and upstream default is true. At 48/60 rows the KF selector is level with v2.
4. **Silent candidate overflow.** `_topk_collect` keeps at most `CAND = 8192` candidates per row (threshold from a
   ~8192-element sample, `OVER = 2`) and drops the rest with no detection and no exact fallback. Never hit on
   workset or synthetic data; the DCP variant hit its cap on real captured inputs in 4/24 calls (there a slow exact
   fallback existed). Validate on captured real logits before trusting exactness.
5. **Nondeterministic ties.** Candidate order is atomic arrival order; with a tie at the k-th score the chosen member
   varied (15/50 calls at bs12 ctx1). Sets are still valid top-k; compare row-sorted sets, never order.
6. **Logits not bitwise.** KF logits differ from aiter by up to 7.6e-6 (fp32 summation order); the live CHECK prints
   `exact=False` while the selected sets are identical.
7. **Limits in the candidate:** host assert rows <= 128 (`_RMAX`); logits must fit 2^31 bytes (32-bit offsets);
   gfx950 only; preshuffle + page 64 only.
8. **Context mix matters.** Heterogeneous contexts cost more than uniform ones at the same mean (pristine bs12
   logits 308 vs 246 us, top-k 174 vs 87 us; top-k doubling mechanism not established). The candidate is flat
   ~0.134-0.138 ms across bs 8-14 on the workset contexts; behaviour on other context mixes was not measured.
9. **KF infrastructure:** KF stops with exit 0 after 3 consecutive orchestration infrastructure errors (this
   campaign had 2, non-consecutive: iterations 12 and 16); 5 of 16 slots were interrupted sessions. Watchers
   must use the run's own exit code + `events.jsonl`, and stash a dirty tree before `--resume`.
10. **Evidence limits:** the e2e numbers name the three-kernel bundle on simulated acceptance (3.61) — speed only,
    no correctness claim; the candidate's correctness evidence is kernel-level (exact top-k scores on workset
    cases, identical sets in kbench and in the live CHECK). No real-acceptance run with KF on.

## Open directions

- **Not isolated:** an indexer-only e2e on the DPA decode (switch only `INFERA_KERNEL_INDEXER`), and a post-KF decode
  profile giving the indexer's in-model time per row range. Cheap first step: count, from the decode log and the
  batch histogram, how many verify steps fall in rows 60-120 and multiply by the kbench per-call saving x 21 layers;
  if that is below the ~3 % run spread, the e2e run is not decisive.
- **Flip conditions on a new model:** larger per-rank batch (more rows above the fused-indexer limit), longer or more
  skewed contexts (logits dominate), or no fused small-row path -> this campaign's gain transfers more directly.
  With an upstream v2 top-k default, only the logits kernel and the >= 72-row selector advantage remain.
- **Structural alternatives:** (a) port the sibling-row K sharing (iter 15) into the small-row fused path
  (the follow-up PR #47276 did a related grouping for 36-48 rows); (b) put the logits kernel into aiter
  `pa_mqa_logits.py` and keep the sglang v2 top-k; (c) give the selector an overflow counter + exact fallback before
  any upstream use; (d) a DCP-shaped task built from captured real inputs (`handoff:kf-campaign-dcp-indexer`).
- **Before the next GPU run:** read `Indexer.forward_cuda` and the top-k backend dispatch in the target sglang
  (LSP/serena: `forward_cuda`, `_get_topk_paged`, `should_use_topk_v2`, `MAX_ROWS`); search sgl-project/sglang and
  ROCm/aiter PRs for `paged_mqa_logits`, `topk_transform_paged_v2`, sibling/MTP-row sharing (e.g. #45307 for the
  fused path); compare the campaign case set with the served rows histogram from a live decode log; capture a few
  real TARGET_VERIFY calls (Python hook with graphs disabled) as an extra unscored case set.

## Related

- handoff:workset-glm52-decode — where the 12.4 % share, shapes and blobs came from.
- handoff:kf-overlay-integration — the overlay method (sitecustomize import hook, gates, CHECK, FORCE_ORIG).
- handoff:kf-campaign-sparse-mla — sibling campaign in the same bundle (same task layout and verification ladder).
- handoff:kf-campaign-moe-mxfp4 — third kernel of the bundle.
- handoff:kf-campaign-fused-indexer — the rows <= 48 path this campaign did not cover.
- handoff:kf-campaign-dcp-indexer — the DCP split indexer (where the selector cap overflow was found on real data).
- handoff:profile-e2e-live-server, handoff:kernel-profiling-overview — how the per-call anchors and batch histograms are taken.
- pdx:kf-decode-overlay, pdx:kernels, pdx:index-share-for-mtp, pdx:decode-step-anatomy, pdx:tools.

## Sources

- KF task "indexer" (2026-10-20): program.md, VALIDATION.md, driver.py, campaign.env (copies in `items/code/task/`).
- KF campaign "indexer" records (2026-10-21): best_result.json, forge_result.json, run_state.json, events.jsonl,
  experience.jsonl, optimization_history.md, best/iter_015/{forge.patch, benchmark.json, validation.txt}.
- KF campaign notes (backup of the campaign workspace instructions, 2026-10-23) and workspace index.
- Pack-up "KF decode kernels e2e" (2026-10-23): README, notes §1/§3/§7/§9, REPRODUCE, environment,
  results/kbench.v0522.log, results/kf_engagement.kfb2.txt, results/decode_bs_distribution.txt.
- Overlay module (historical names), indexer part; kbench script.
- Upstream PR notes (2026-10-29/30) §6 and the patch upstream tracking table.
- GLM-5.2 kernel catalog (kernel_registry, Infera PR #221, open): kernel.indexer.json; research notes T5, T6.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `MIGRATION.md` (private cross-package symlink replaced with the published Forge reference).
- `current_forge.sh` (private cross-package symlink replaced with the published Forge reference).
- `items/code/indexer.kf-iter15-c2cacf5f.forge.patch` (unreleased historical overlay, diff or raw log).
- `items/code/task/campaign.env` (campaign-site environment snapshot; published environment and run evidence retained).
- `items/result/experience.jsonl` (raw Forge conversation and search traces).

## Archived source excerpts

The following original Python source is retained as text. In the historical
command its original path ends in `.py`. These files need the original engine
and driver environment or are code excerpts rather than standalone tools. Use
the active task packages for a new run.

- [`items/code/integration/kbench.py.txt`](items/code/integration/kbench.py.txt)
- [`items/code/task/driver.py.txt`](items/code/task/driver.py.txt)
