# KF campaign: DCP4 split indexer (owned-page logits + local top-2048 + all_gather merge) — 2.39x synthetic, slower in-model

## Purpose

A complete KernelForge (KF) campaign result for the DSA indexer of GLM-5.2-MXFP4 on MI355X (gfx950) when the decode
leg runs with decode context parallelism (DCP4: TP4 EP4 DP1, `--dcp-size 4`). On each DCP rank the indexer scores the
query rows only against the index-K pages that rank owns (pages r, r+4, ...), keeps a local top-2048, packs
(score, position), all-gathers the four packs and merges them to the global top-2048 KV slots. It runs 21x per
TARGET_VERIFY step (indexer shared across MTP layers), at ~200-290 verify rows per step at the served load.

This is the **negative example** of the KF set: the campaign produced an exact, 2.39x-faster kernel on its driver
(3 kept iterations in ~5.5 h), it re-measured 2.0-2.7x in the serving image and was "never slower, always exact" on an
all-rows synthetic sweep, it engaged in the live server and passed the live CHECK — and the decode got **slower**
(TPOT mean 19.44 / 19.26 -> 21.33 / 21.13 ms with DCP sparse + indexer, 21.51 ms indexer alone). A replay on 24
**real** captured calls found the reason class: the KF selector has a fixed 8,192-candidate buffer and an exact but
slow whole-row fallback; real logits overflowed it in 4/24 calls (0.20-0.28x, 1.8-2.5 ms vs 0.5 ms), and the kernel
was not exact on real data (1-3 rows differ in 10 of 24 calls per the raw replay; the pack-up notes say 11). Synthetic driver inputs never reached either.

Transferability: [agnostic] for the method lessons (real-input validation before e2e; audit optimizer-written
selection kernels for capacity caps and fallbacks; live CHECK on a warm-up call is not a real-input check; a layout
change re-derives the kernel set); [arch:DSA] [arch:MTP] for the kernel content (sparse-attention indexer with a
top-k over a long context, split across context-parallel ranks).

Takeaway for a new model: for any data-dependent kernel (top-k / selection / sampling / routing with caps,
thresholds or fallbacks), build or at least validate the KF dataset from inputs captured in the live stack, and run
that replay **before** the e2e round; it costs one eager capture round plus minutes on one GPU, and here it would
have predicted the e2e regression.

Tree position: parent `handoff:kf-overlay-integration` (the drop-in overlay that integrates this kernel). Siblings:
`handoff:kf-campaign-dcp-sparse` (same DCP layout, the other kernel of kdc1), `handoff:kf-campaign-indexer` (the
non-DCP indexer campaign whose selector design this one reused). Related: `handoff:workset-glm52-decode` (operator
ranking; DCP shapes came from server metrics, not that workset). Covered inline: task build, gate, campaign iterations,
verification ladder, real-input capture/replay, e2e, traps.

## How to run

Commands in `items/command`; task files in `items/code/task/`; verification scripts in `items/code/verify/`; the
overlay path for this kernel in `items/code/overlay_dcp_indexer_excerpt.py`; best patch
`items/code/dcp_indexer.kf-iter4-09f754e5.forge.patch` (pristine -> iter 4, one file).

1. **Find out which kernels the layout actually runs.** The DPA-tuned KF overlay (sparse MLA + indexer + MoE) was a
   no-op on DCP decode: DCP uses `_forward_triton_dcp` -> `triton_sparse_mla_decode_splitk`, the indexer goes through
   `Indexer._dcp_split_decode_topk` with a local `topk_func`, MoE is EP4 (outside the EP1 KF MoE), and rows ~200-290
   exceed the 128-row cap of the DPA KF logits kernel. A/B kda1 vs kdb1: TPOT 19.44 / 19.26 vs 19.38 / 19.26 ms,
   score 27,062 / 27,051 vs 27,077 / 27,033 tok/s/chip. Engagement log: no `triton_sparse_mla_fwd` decode call, MoE
   all `-> orig`, logits KF only at rows 72/96. Re-derive targets per parallel layout.
2. **Derive shapes from the served load.** DCP decode is DP1, so every rank holds all running requests. Server
   metrics of the ppdc runs: running requests per decode sample C56 mean 32 (p10 19, p50 34, p90 43), C64 mean 39,
   C72 mean 45 -> TARGET_VERIFY rows = 6 x that. Cases: bs_graph 24 / 32 / 40 / 48 / 64 with P = 4.6 / 16 / 26 / 22 /
   21 % (running requests of C56 + C72 snapped to the capture list); scored T192..T384 (86 % of the mass), T144
   timed but unscored.
3. **Build the task** (`items/code/task/`): `dcp_indexer_kernel.py` = the production pipeline of the serving tree
   reduced to one rank (aiter gluon paged-MQA logits over the owned pages, pad, `sgl_kernel.fast_topk_v2`, verbatim
   triton pack and merge), public `dcp_indexer_topk` keeping the production contract ([T, 2048] int32 slots, -1
   padded); the all_gather is modelled by passing the other three ranks' packs as an input. `driver.py` (protected
   oracle): a torch re-implementation of all 4 ranks with the production logits; index-K pool = 147,824 pages x 64
   tokens x (128 fp8 + 4 B ue8m0 scale) written by the production writer `indexer_k_quant_and_cache`, preshuffled;
   contexts lognormal (median 89k, p90 283k tokens), 6 sibling rows per request with lengths L+1..L+6 sharing one
   page table. Timing = KF's `graph_harness.py`, CUDA-graph replay over 4 index-K pools (N_LAYERS = 4).
4. **Gate = exact sets.** case_snr = 100 dB only if every row's global top-2048 slot SET equals the oracle's (order
   free), else -10 log10(1 - mean recall); campaign gate 60 dB (recall >= 0.999999). Pristine passes at 100 dB.
5. **Launch** `kernel-agents forge-loop` (KernelForge f107746) with `--fellow triton-fellow --snr-threshold 60
   --gpu-target gfx950 --target-functions dcp_indexer_topk,_aiter_paged_mqa_logits,pack_candidates_triton,...`,
   campaign workspace on shared storage, `--resume` after preemption, `--deadline-unix` for lend deadlines.
   `program.md` pointed at the non-DCP KF indexer candidate as prior art (its 3-kernel est / collect / select top-k).
6. **Verify outside KF, in this order** (the order that would have saved the e2e rounds):
   a. kernel A/B in the serving image with the task driver (pristine file vs candidate);
   b. all-rows sweep on synthetic inputs (`items/code/verify/dcp_indexer_allrows.py`);
   c. **real-input replay**: capture round with the overlay's dump hook (`INFERA_KERNEL_DUMP_DCP_IDX=<dir>`, rank 0,
      layer 10, every 100th TARGET_VERIFY call after 500, max 24) and `--disable-cuda-graph` (Python hooks do not run
      under graph replay), then `items/code/verify/dcp_indexer_realdata.py <dir>`: per call prod vs KF time, exact rows
      of each vs the oracle, sibling-table check, selector fallback count and candidate-count max vs the cap;
   d. e2e A/B, one variable (`INFERA_KERNEL_DCP_INDEXER=1` on the decode leg), same node as the reference.
7. **Decision rule**: keep only if the real-input replay is exact in every row and has no slow calls, and TPOT drops
   beyond the ~3 % node spread against a same-node reference. Here: rejected (kept disabled for serving).

Cheap analysis before a GPU run (what would have decided this one without e2e):
- Read the candidate KF returns, not only its score: `grep -n "_SEL_CAND\|fallback\|cap" dcp_indexer_kernel.py`. The
  selector header states the guard ("the candidates hold the exact top-k iff k <= count <= CAND ... otherwise the
  workgroup runs an exact count search over the whole row ... never taken on the driver's rows"). A comment saying
  a branch is never taken on the driver's data is a flag that the driver does not cover it.
- Compare the driver's input distribution with the served one on the dimension the data-dependent branch keys on:
  here the candidate count above a sampled threshold depends on the real logits distribution and on context length;
  real captured calls reached maxlen ~690k tokens vs the driver's lognormal (median 89k, p90 283k).
- Read the dispatch and gates in the overlay against the served row counts (rows 6-48 went to the original in the
  live logs; rows 72-576 to KF), and check `owned_inputs` (sglang `dsa_dcp_split_indexer.py`) for zero-length owned
  rows (the KF lessons flag that aiter's VarCtx walk stops at the first zero-length row).
- Upstream: `gh pr list -R sgl-project/sglang --search "dcp indexer"` and `--search "fast_topk"` before porting; no
  upstream PR was opened for this kernel.

## Result

Summary: KF best 2.388587x (iter 4, 09f754e5, exact on synthetic inputs); on 24 real captured calls 20 were 1.36-2.35x
faster, 4 were 0.20-0.28x (selector cap overflow) and 10 were inexact; e2e TPOT mean +9.7 % (sparse + indexer, kdc1) and
+10.6 % (indexer only, kde1, one bench) vs the same-node DCP reference. Status: rejected. Evidence: experiment, except
where marked code read or inference.

### KF campaign (campaign 6da76f62, triton-fellow, gate 60 dB, KernelForge f107746, 2026-10-23/24)

KF score = mean over scored cases of (pristine case ms / candidate case ms), minimum over 3 repeated measurements.
Pristine raw mean 0.361 ms (case times T144 0.230703 unscored, T192 0.360494, T240 0.374874, T288 0.409045,
T384 0.351834 ms). Full table with case times: `items/result/iterations.csv`.

| iter | decision | KF score | case ms T192 / T240 / T288 / T384 | what changed (KF plan + lesson file) |
|---|---|---|---|---|
| 1 | KEEP | 1.488407 | 0.2224 / 0.2591 / 0.2627 / 0.2639 | aiter VarCtx length-balanced logits schedule (WavePerEU 4, ChunkK 128 if T <= 192 else 256; bit-identical logits) + a two-pointer merge kernel (no `torch.cat`, int32 keys, 31-step count search), element-wise equal to the old merge on 56 stress inputs |
| 2 | (no result) | | | session interrupted after a node change; its stashed selector variant (LDS-compact collect) was later measured exact but slower than sgl-kernel at T384 |
| 3 | KEEP | 1.761125 | 0.1688 / 0.2179 / 0.2264 / 0.2521 | in-file exact 3-kernel selector replaces `fast_topk_v2` + pack: est (threshold from 64 x 128 sampled logits aiming at 2 x k candidates), collect (one pass, one atomic per 1024-element warp piece), select (count search on order-preserving int32 keys, ~6 probes average, max 13); cap 8,192 candidates per row; whole-row exact fallback when count < k or > cap; tie-break by lowest column index (a tie bug at row 74 was found and fixed in this iteration) |
| **4** | **KEEP (best, integrated)** | **2.388587** | 0.1336 / 0.1551 / 0.1675 / 0.1746 | persistent Gluon logits kernel: 256 CUs x 2 CTAs, one 64-token page per stage, the 6 sibling rows of a request share each K tile; bit-exact; logits us T144..T384 59 / 79 / 96 / 101 / 103 vs aiter VarCtx 82 / 112 / 151 / 153 / 175; issue-bound per counters (MFMA busy = theoretical, MFMA/VALU co-issue ~1/3); commit 09f754e5 |
| 6 | (no result) | | | session interrupted (stale running session reconciled); no analysis recorded |
| 5, 7, 8, 9 | ORCHESTRATION_ERROR | | | "specialist infrastructure failed before any analysis was produced" (5, 7), "orchestration backend exceeded 1800 s timeout" (8, 9); after the third consecutive error KF terminated (`termination_reason: orchestration_failed`) with exit 0 |

Validation of every kept iteration: "Full suite: PASS SNR=100.0dB". Iterations took 57 / 78 / 86 min (1 / 3 / 4);
launch 10-23 13:06, best at 18:39, terminated 10-24 03:32 (KF event-log times; the time zone was not recorded). Next levers named by KF at iter 4 and never tried:
CTA tail imbalance (second CTA per CU finishes last, 47 vs 60 us average), select + merge (~65 us).
Evidence: experiment (KF records; imported into the kernel catalog, not re-run there).

### Verification ladder (`items/result/kernel_level.csv`, `items/result/real_input_replay.csv`)

| check | inputs | result | verdict at the time |
|---|---|---|---|
| serving image (v0.5.22-based), task driver, CUDA graph | synthetic driver cases | P-weighted 0.331902 -> 0.141328 ms; per case 2.03x (T144) 2.67x 2.43x 2.45x 2.02x (T384); 100 dB every case | pass |
| all-rows sweep, v0.5.21-based image | synthetic, rows 6..576 | 1.03x (rows 12) .. 2.69x (rows 192), exact at every row count; never slower | pass |
| live CHECK in the e2e server (first eligible eager call = pre-capture warm-up, rows 576) | warm-up batch | "identical slot sets in 576/576 rows" on all 4 ranks | pass |
| **real-input replay** (24 captured TARGET_VERIFY calls, DCP rank 0, layer 10, serving image) | captured from a live DCP decode (kdf1) | 20/24 calls KF 1.36-2.35x faster; **4/24 calls 0.20-0.28x** (KF 1.8467-2.5381 ms vs prod 0.4946-0.5226 ms); **KF not exact in 10/24 calls** (1-3 rows each), prod exact in 24/24 | **fail** |

Real-input detail (first-hand, raw replay output):
- The 4 slow calls (010, 016, 017, 018) are exactly the 4 calls with selector fallback rows > 0 (6 / 2 / 1 / 2 rows),
  and the only calls whose maximum candidate count exceeded the 8,192 cap (9,169 / 8,957 / 8,565 / 8,509); all 20 other
  calls had fallback = 0 and max counts 5,368-8,088. Code read of the candidate: the fallback runs inside the select
  kernel (one program per row) as 1 + 31 + 1 + 1 full passes over the row's owned logits in 2,048-wide tiles. The
  time of the fallback alone was not isolated.
- Calls 000-009: rows 96-132, maxlen 108,917-228,018 tokens, prod 0.1250-0.1601 ms, KF 1.36-1.60x. Calls 010-023:
  rows 258-366, maxlen 672,907-696,181 tokens, prod 0.4727-0.5226 ms, KF 2.22-2.35x when no fallback.
- Non-exact calls: 008, 009, 010, 011, 012, 016, 018, 019, 020, 023 (10 calls; the pack-up notes say 11, the catalog
  run record says 10; the raw output supports 10). They include calls without any fallback (e.g. 008, 009, 011), so
  the cap overflow does not explain them. Cause not established.
- Sibling page tables were identical in every group of every call (the 6-row shared-K fusion always applied), so the
  fused logits kernel's per-row fallback pass was not involved.

### e2e (`items/result/e2e.csv`)

Same-node P4D4 (prefill PP4 on GPUs 0-3, DCP4 decode on GPUs 4-7, KV over HIP IPC), SGLang v0.5.22-based tree
(93034eba91), AgentX C56, 3600 s, **simulated acceptance 3.61 (speed only, no correctness claim)**:

| round | node | KF kernels on decode | score tok/s/chip (A1 / A2) | TPOT mean ms | TPOT p90 ms | vs reference |
|---|---|---|---|---|---|---|
| kda1 (reference) | A | none | 27,062 / 27,051 | 19.44 / 19.26 | 21.58 / 21.47 | — |
| kdc1 | A | DCP sparse iter5 + DCP indexer iter4 | 25,578 / 25,683 | 21.33 / 21.13 | 26.68 / 26.76 | TPOT +9.7 % / +9.7 %, score -5.5 % / -5.1 % |
| kde1 | A | DCP indexer iter4 only | n/a (A1 only; no aiperf JSON) | 21.51 | 26.74 | TPOT +10.6 % |
| kdg1 | C | DCP sparse iter5 only | 27,306 / 27,400 | 18.92 / 18.82 | 21.04 / 20.96 | -2.7 % / -2.3 %, other node, inside ~3 % spread |

kde1's TPOT is recomputed from `profile_export.jsonl` (inter_token_latency, profiling phase) because the stack was
stopped at the node's end before aiperf wrote its JSON; the same recomputation gives 19.43 ms for kda1 A1 (JSON 19.44).
The p90 jump (21.6 -> 26.7 ms) is larger than the mean jump. Replicates: 2 benches per round, 1 round per arm.

Engagement (live decode logs of kdc1 and kde1, first occurrence per (decision, rows) per process, 4 ranks):
rows 72 / 96 / 144 / 192 / 240 / 288 / 384 / 480 / 576 logged both `-> KF` and `-> orig`; rows 6 / 12 / 24 / 48 only
`-> orig`. The mode flag that gates KF is set only when the call comes through `Indexer._get_topk_paged`; which gate
sent rows 6-48 (and the `-> orig` entries at larger rows) to the original was not established. No `RAISED` line.

Attribution: the pack-up states the selector fallback is the in-model regression. That is an inference from the
replay (4/24 sampled calls slow, all with fallback) plus the e2e direction; per-kernel in-model timing of the indexer
path with KF on was never measured, and the captured calls come from an eager-decode round whose batches may differ
from graph mode.

### Status

**Rejected for serving** (kept disabled; `rejected` in summary.json). KF best = integrated version (iter 4,
09f754e5), score 2.388587 on synthetic data. The campaign ended on infrastructure errors, not convergence. The DCP work
was then deprioritized (10-25, lower priority than DPA); the real captures were not turned into a KF dataset.

## Environment

See `items/env/environment.md`. MI355X (gfx950). Campaign: `${KF_IMAGE}` (public SGLang v0.5.21 ROCm 7.2 MI35x image,
torch 2.9.1+rocm7.2, triton 3.7.0) + KernelForge f107746 on one GPU of a `<tuning-node>`. Serving / e2e: `${IMAGE}`
(SGLang v0.5.22-based ROCm image + local patches) with the SGLang tree at overlay commit 93034eba91, one 8-GPU node
per round (`<node-A>` .. `<node-D>`), model `${MODEL_DIR}` = GLM-5.2-MXFP4.

## Watch out

- **Synthetic exactness and speed did not transfer.** Driver, serving-image driver run, all-rows sweep and live CHECK
  all passed; real inputs failed both speed (cap overflow) and exactness. The live CHECK ran once, on a warm-up batch.
- **Optimizer-written selection kernels carry fixed capacities.** Here: 8,192 candidates per row with an exact but
  slow whole-row fallback. The non-DCP KF top-k of the same family has the same cap with silent candidate drop and no
  fallback, and tie order depending on atomic arrival (see `handoff:kf-campaign-indexer`).
- **Inexact rows on real data, cause unknown**: do not assume the fallback is the only defect.
- **Different nodes are not a comparison**: kdg1 (sparse only) ran on another node; its -2.3..-2.7 % is inside the ~3 %
  node-to-node spread. kdc1 / kde1 vs kda1 are same-node.
- **kde1 has one bench and a recomputed TPOT** (method cross-checked on kda1: 19.43 vs 19.44 ms).
- **Capture round speed is not a perf number** (eager decode, TPOT ~56 ms) and its batches are not graph-mode batches.
- **The capture is large** (one layer's index-K pool + 24 calls = 1.6 GB in total) and has no recorded digest.
- **KF infra**: KF exits 0 after 3 consecutive orchestration errors, so a watcher sees "finished"; resume with
  `--resume` (here `FORCE_RESUME=1` in the launcher). A KF PreToolUse hook blocked writing `test_*.py` and heredoc
  writes in scratch; rocprofv3 writes `.rocprofv3/` into the campaign dir.
- **Layout sensitivity**: the DPA overlay did nothing on DCP; this DCP kernel does nothing on DPA. Prove engagement
  from the decision log per row count, not from the switch.
- Simulated acceptance (3.61) makes the e2e a speed measurement only; no full-model correctness was run with KF on.

## Open directions

Not tried / not isolated:
- Per-kernel in-model timing of the DCP indexer with KF on vs off (profiler on a live DCP stack). It would confirm or
  refute the fallback as the e2e cause and show how often fallback rows occur over a full run.
- The selector's worst case was never bounded: options are a larger or adaptive cap (re-estimate the threshold when
  count > cap instead of a whole-row serial fallback), a multi-program fallback, or keeping `fast_topk_v2` and taking
  only the iter-4 logits kernel (the logits kernel alone was bit-exact and was the largest single gain: 1.76x -> 2.39x).
  The "logits-only" hybrid was never measured on real inputs or e2e; the iter-4 candidate (see the patch) already
  has module switches `_LOCAL_TOPK = "infile" | "sgl"` and `_LOGITS = "infile" | "aiter"` for exactly this A/B.
- Root cause of the 1-3 non-exact rows per call: diff the mismatching rows' slot sets against the oracle and check
  whether the dropped / added slots sit at the 2048-th score (tie) or not, whether -0.0 / NaN logits occur on real
  data, and whether owned length 0 rows occur (aiter VarCtx walk stops at the first zero-length row; KF lesson iter 3).
- Use the captured calls as the KF dataset (scored cases from real calls, plus the 4 overflow calls as must-pass
  cases) and re-run the campaign; never done (DCP was deprioritized 10-25).
- Iteration 4's own next levers (CTA tail imbalance, select + merge ~65 us) and `sched_group_barrier` / `s_setprio`.
- Rows 6-48 never reached KF in the live server; whether they matter at other concurrencies was not checked. The
  overlay gate (`ok = ...` in `items/code/overlay_dcp_indexer_excerpt.py`) ANDs the TARGET_VERIFY mode flag,
  `SGLANG_DSA_FUSE_TOPK`, `not metadata.force_unfused_topk`, `SPLIT_INDEXER_TRITON`, page 64, world 4, top-k 2048 and
  int32 lens; log each term per row count once to learn which one routes those rows to the original (cheap, one run).

Conditions under which the GLM-5.2 conclusion could flip on a new model:
- Shorter contexts or a flatter logits distribution keep the candidate count under the cap; then the kernel's 2-2.7x
  could show up e2e (the 20 non-overflow calls were 1.36-2.35x faster). Measure the candidate-count distribution on
  real calls first.
- A larger DCP degree or a smaller top-k changes rows per rank and owned context per rank, i.e. the shapes the
  selector and the logits kernel were tuned for.
- If the indexer is a small share of the DCP decode iteration on the new model, even a correct 2x may stay inside
  run noise; get its time share from a decode profile first (`handoff:profile-e2e-live-server`).

Structural alternatives if this lever stalls: avoid the split indexer (DCP without `SPLIT_DECODE_INDEXER`, or a
non-DCP decode layout such as DPA, where the KF sparse MLA + indexer + MoE bundle reduced GLM-5.2 TPOT 14.7-15.3 -> 11.2-11.3 ms
(a different layout and kernel set; not evidence for the DCP indexer)); move the top-k to a different algorithm family (radix / bucket select with no candidate buffer); or reduce
indexer calls (index sharing across MTP layers was already on: 21 calls per verify step).

## Related

- `handoff:kf-campaign-dcp-sparse` — the other DCP4 kernel (split-K sparse MLA + LSE), e2e open (other-node A/B inside the ~3 % node spread).
- `handoff:kf-campaign-indexer` — non-DCP indexer campaign (logits + top-k); its selector design was reused here; cap and tie hazards.
- `handoff:kf-campaign-sparse-mla` — the DPA sparse MLA campaign (positive example, verification ladder).
- `handoff:kf-campaign-fused-indexer` — the rows <= 48 indexer path (time-share trap).
- `handoff:kf-overlay-integration` — overlay mechanism, gates, CHECK, capture hook.
- `handoff:workset-glm52-decode` — operator ranking used for the DPA campaigns.
- `handoff:profile-e2e-live-server` — how to get per-kernel time share in a live server.
- `pdx:kf-decode-overlay`, `pdx:decode-step-anatomy`, `pdx:kernels`, `pdx:tools`.

## Sources

- KF campaign record dcp_indexer (2026-10-23/24): `run_state.json`, `events.jsonl`, `optimization_history.md`,
  `lessons/iter_00{1,3,4}.md`, `best/iter_00{1,3,4}/{benchmark,publication}.json`, `validation.txt`, `forge_result.json`.
- KF task dcp_indexer: `program.md`, `campaign.env`, `driver.py`, `dcp_indexer_kernel.pristine.py`; candidate iter 4 source.
- Pack-up "kf-dcp-and-fused-indexer" (2026-10-25): README, notes, REPRODUCE, environment, `results/summary.tsv`,
  `results/dcpk` serving-image log, `results/dcp_indexer_realdata.kdf1.txt`, `results/dcp_indexer_allrows` sweep,
  env / dryrun files of kda1, kde1.
- Pack-up "kf-decode-kernels-e2e" (2026-10-23), notes 9-12 (DCP shapes, DCP A/B, DCP KF e2e, real-input replay),
  `results/kf_engagement.kdb1-dcp.txt`, `results/summary.dcp.tsv`.
- Live decode logs of kdc1 / kde1 (engagement and CHECK lines, read 2026-11-02).
- Kernel catalog (Infera PR #221, open): `kernels/dcp_indexer/kernel.json`, `runs/dcp-indexer-real-input-replay.json`,
  `EVIDENCE.md`, `REDACTION.md`.
- Research notes T5 (KF catalog) §3-§6, T6 (KF lessons) §2-§4.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `MIGRATION.md` (private cross-package symlink replaced with the published Forge reference).
- `current_forge.sh` (private cross-package symlink replaced with the published Forge reference).
- `items/code/dcp_indexer.kf-iter4-09f754e5.forge.patch` (unreleased historical overlay, diff or raw log).
- `items/code/task/campaign.env` (campaign-site environment snapshot; published environment and run evidence retained).

## Archived source excerpts

The following original Python source is retained as text. In the historical
command its original path ends in `.py`. These files need the original engine
and driver environment or are code excerpts rather than standalone tools. Use
the active task packages for a new run.

- [`items/code/task/driver.py.txt`](items/code/task/driver.py.txt)
- [`items/code/verify/dcp_indexer_allrows.py.txt`](items/code/verify/dcp_indexer_allrows.py.txt)
- [`items/code/verify/dcp_indexer_realdata.py.txt`](items/code/verify/dcp_indexer_realdata.py.txt)
