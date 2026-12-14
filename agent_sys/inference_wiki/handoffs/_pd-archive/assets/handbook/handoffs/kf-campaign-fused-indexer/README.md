# KF campaign: gfx950 fused decode DSA indexer (rows <= 48) - exact 1.33-1.40x operator, no end-to-end gain

## Purpose

A complete KernelForge (KF) campaign result for the operator that serves every small decode indexer call of
GLM-5.2-MXFP4 on MI355X (gfx950): SGLang's `Gfx950FusedIndexer.run`, four JIT-built HIP kernels (dual bf16 GEMV ->
k-norm/rope/Hadamard/fp8-quant + index-K cache write -> paged fp8 MQA logits + 12-bit histogram -> top-2048 + page-table
transform). `Indexer.forward_cuda` sends every DECODE / TARGET_VERIFY call with 1 <= rows <= 48 here and returns before
the standard indexer (`_get_topk_paged`) (code read). It is the counter-example of the KF series: the kernel work
succeeded (exact, 1.36x in the serving image, KF best 1.40x), and the deployment did not get faster.

| stage | outcome |
|---|---|
| campaign (hip-fellow, exact gate, 2 segments, 10 iterations) | KF score 1.328x at iter 4 (integrated), 1.400x at iter 10 (best, not integrated) |
| kernel A/B in the serving image | iter 4 P-weighted 0.103551 -> 0.076192 ms (1.36x), T36/T48 1.47x, all 8 cases exact |
| e2e #1, DPA same-node C56 (kfc1 vs kfb3) | TPOT 11.25 / 11.25 vs 11.17 / 11.29 ms: no measurable change (different nodes) |
| e2e #2, PD 4+4 C80 (llr22) | switch on, patch target module absent in that image: a silent no-op |
| e2e #3, PD 4+4 C104, EAGLE 3/1/4 (llr42) | engaged on rows 4..48, live CHECK exact, score 47,674 vs 48,408 (-1.5 %, single run), not kept |
| upstream (sglang PR #47276, re-engineered) | -1.8 % median ITL at TP8 120k conc 8; its first port without rows-per-request grouping was ~2 % slower |

Transferability: [agnostic] for the method lessons (time-share ceiling before a campaign, engagement proof per served
shape, module-path trap, integrated != best); [arch:DSA] [arch:MTP] for the kernel content (the MTP verify rows of one
request share their page table, so a K page can be loaded once per request).

Takeaway for a new model: before launching a KF campaign, multiply the plausible per-call saving by calls per decode
iteration and compare it with the e2e noise band (here ~0.57 ms of ~40 ms = ~1.4 % vs a ~3 % spread). Build the task
cases from the deployment's actual rows-per-request (draft-token count) and per-rank batch histogram, and re-check them
when the target stack changes its MTP depth: this kernel was specialised for 6 rows per request and was finally tried
on a stack with 4. Every number in this handoff is GLM-5.2-MXFP4 on MI355X with these stacks and simulated acceptance;
none of them (speedups, 21 calls, ~40 ms, ~3 % spread) carries to another model - recompute each one there.

## How to run

Commands: `items/command` (step functions). Task files: `items/code/task/`. Kernel patch: `items/code/`.

| step | what was done | why / decision |
|---|---|---|
| 0 | Target choice. Chosen on 10-23/24 because rows <= 48 were 33 % of decode steps at C80 (a teammate's 4+4 kit) and 88-93 % at C56 (same-node P4D4), after the KF indexer campaign was found to engage only at 60..120 rows (code read of `Indexer.forward_cuda`: rows <= 48 go to `Gfx950FusedIndexer`). | This was **step share**. The time share (whole fused call ~0.1 ms x 21 layers = ~2 ms of a ~40 ms iteration) was computed only after the e2e. Do step 0 of `items/command` first. |
| 1 | Task dir: the four production `.cuh` sources copied into one Python file as string constants, JIT-built through SGLang's `load_jit` with production flags; `fused_decode_indexer` keeps the production keyword signature; `Workspace` reused. `campaign.env`: `FELLOW=hip-fellow`, `SNR=60.0`, `TARGET_FUNCTIONS=fused_decode_indexer,modules,Workspace,SRC_DUAL_GEMV_BF16,SRC_QK_ROPE_HADAMARD_QUANT,SRC_PAGED_MQA_LOGITS,SRC_TOPK_TRANSFORM`. | Exposing the HIP sources as named Python symbols lets KF edit the kernels and the host selection in one file. |
| 2 | Oracle = the image's own production kernels on the same inputs (`driver.py`): identical top-2048 slot set per row (order free) AND identical bytes of this step's K write -> case_snr 100, else -10 log10(1 - recall), K mismatch -> -100. Gate 60. Pristine passed all 8 cases at 100 (contexts up to 600,006). | Selection ops are not SNR-comparable; exactness is the only safe gate (the sister indexer task showed a 30 dB score gate admits recall ~0.85). |
| 3 | Cases: rows = 6 x bs, bs 2/4/6/8 with P 24/31/29/16 % (per-rank batch of the same-node DPA runs, bs 1..8 renormalised), all scored; contexts lognormal median 180k (sigma 0.9, [4096, 600k]), 6 sibling rows per request with lengths L+1..L+6 and one shared page table; 34,787-page index-K pool written by the production writer; 4 pools per graph replay (working set above the 256 MB MALL). | Synthetic but shaped from measured distributions. **Fixed 6 rows per request** (EAGLE 5/1/6) - the assumption that later did not hold. |
| 4 | `kernel-agents forge-loop ... --fellow hip-fellow --snr-threshold 60 --gpu-target gfx950`, one GPU, state on shared storage; segment 1 09:01-18:36, segment 2 from 18:38 until the node lease ended. | Kept bests at iterations 1-4, 8, 10; iteration 10 published ~14 h after the start; the lease ended before iteration 11. |
| 5 | Kernel A/B of the integrated candidate in the serving image (same driver, CUDA graph). | Confirms the KF number outside the campaign container: 1.36x P-weighted. |
| 6 | Overlay integration (`items/code/overlay_fused_indexer_excerpt.py`): import hook replaces `Gfx950FusedIndexer.run`; gate = bf16 weight path present, `seqlens is row_ends`, production workspace present; any exception -> original for the rest of the process; live CHECK (slot sets) on the first eligible eager call; one decision line per (decision, rows). | Same mechanism as the other KF kernels (`handoff:kf-overlay-integration`). |
| 7 | e2e A/B, one variable (overlay + switch on the decode leg; dryrun token diff = exactly that). Read score, TPOT, decode step p50, and the decision log per served row count. | Decision rule used: keep only if the step time drops and the score beats the reference beyond its own spread. llr42 failed both (step p50 +0.7 ms). |

Cheap analysis that should precede a GPU run for this kind of operator (what would have changed the plan here):
- **Ceiling**: per-call time from the workset or a live profile x calls per iteration (21 here, with
  `index_share_for_mtp_iteration`) / iteration time. If the best plausible saving is below the run/node spread, an e2e
  A/B will not resolve it; plan a per-kernel in-model profile instead (`handoff:profile-e2e-live-server`).
- **Served shapes**: `--speculative-num-draft-tokens` of every stack the kernel is meant for, and the per-rank decode
  batch histogram; rows = draft tokens x batch. Score those row counts, including non-multiples of the group size.
- **Module location in each target image**: `importlib.util.find_spec` on both
  `sglang.srt.layers.attention.dsa.gfx950_fused_indexer` and `sglang.kernels.ops.attention.dsa.hip_gfx950.fused_decode`.
- **Upstream**: `gh pr list -R sgl-project/sglang --search "gfx950 fused indexer"`; open PR #45307 (KV-page sharing
  across MTP rows for <= 18 rows at >= 96k) attacks the same redundancy.

## Result

Summary: the campaign produced an exact kernel (KF score 1.328x integrated / 1.400x best; 1.36x P-weighted in the
serving image), and no e2e gain in three tries: neutral at DPA C56 (TPOT 11.25 vs 11.17-11.29 ms, different nodes),
a no-op at PD C80 (module path), and -1.5 % at PD C104 with EAGLE 3/1/4 (single run, engaged and exact). Evidence class:
experiment for all numbers below except where marked code read / inference; e2e runs use simulated acceptance.

### KF campaign (campaign 9518d5d2, hip-fellow, gate 60, KernelForge f107746, 2026-10-24)

KF score = mean over the four scored cases of (pristine case ms / candidate case ms); KF wall baseline 0.1298 ms ->
0.0880 ms (iter 4) -> 0.0851 ms (iter 10). Kept iterations only (`items/result/iterations.csv`); every kept iteration
validated "Full suite: PASS SNR=100.0dB" (exact sets and K bytes). Evidence: experiment (KF record, imported into the
kernel catalog, not re-run there).

| iter | KF score | T12 / T24 / T36 / T48 ms (pristine 0.05097 / 0.086381 / 0.130792 / 0.164742) | what changed |
|---|---|---|---|
| 1 | 1.179556 | 0.044801 / 0.071721 / 0.109941 / 0.138851 | logits kernel: prefetch-pipelined page loop (page ids one per lane, buffer-resource loads), longest rows dispatched first, permlane swap reduction, 32 blocks per row; lesson "n3 now issue-bound" |
| 2 | 1.214210 | 0.04358 / 0.071101 / 0.102551 / 0.137632 | top-k blocks per row 64 -> 48 |
| 3 | 1.277483 | 0.043451 / 0.070591 / 0.096511 / 0.121312 | sibling-group logits kernel for rows >= 36: each K page loaded once per 6-row request group, page-balanced persistent grid; device-side check that siblings share page ids, else per-row general path (exact either way) |
| **4** | **1.328203** | 0.04355 / 0.070791 / 0.088921 / 0.113511 | grouped kernel at 16 waves with queries in LDS + block-gated fine-histogram flush; `prank_fit_g` shrinks top-k G for the persistent-rank form; commit 1748c11c - **integrated** |
| 8 | 1.360513 | 0.04332 / 0.063541 / 0.089801 / 0.113651 | 2-D 3-row sibling groups for rows 18..30 (multiples of 6): T24 70.1 -> 63.7 us |
| **10** | **1.399768** | 0.041921 / 0.061561 / 0.085911 / 0.113021 | barrier-free wave-ballot top-k rank, cursor zeroed in node 2; commit 8dcc5a11 - **campaign best, not integrated** |

Iteration-4 host constants that matter later: `SIBLING_ROWS = 6`, `GROUP_MIN_ROWS = 36`; the grouped kernel is chosen
when `rows % 6 == 0 and 36 <= rows <= 48` (code read of the iter-4 source; the C++ launcher hard-codes `HOST_GR = 6`).

### Kernel A/B in the serving image (`items/result/kernel_ab.csv`)

| case | pristine ms | KF iter 4 ms | speedup | correctness |
|---|---|---|---|---|
| T12_bs2 | 0.050850 | 0.043371 | 1.17x | case_snr 100 (12/12 rows identical, K write ok) |
| T24_bs4 | 0.087051 | 0.070711 | 1.23x | 100 |
| T36_bs6 | 0.131171 | 0.089451 | 1.47x | 100 |
| T48_bs8 | 0.164512 | 0.112011 | 1.47x | 100 (contexts up to 600,006) |
| P-weighted | 0.103551 | 0.076192 | 1.36x | all 8 cases (2 context draws per bs) |

Evidence: experiment (serving image, GPU 0 of an e2e node, CUDA graph, 4 index pools per replay). Never measured at
kernel level: rows that are not multiples of 6, rows-per-request other than 6, iteration 10 in the serving image.

### e2e (`items/result/e2e.csv`; simulated acceptance, speed only)

| comparison | reference | with fused indexer | delta | status | evidence |
|---|---|---|---|---|---|
| DPA same-node P4D4, C56, EAGLE 5/1/6 sim 3.61: kfc1 vs kfb3 (both with the sparse + indexer + MoE KF bundle) | kfb3 TPOT 11.17 / 11.29 ms, score 25,456 / 25,645 (node C) | kfc1 TPOT 11.25 / 11.25 ms, score 25,366 / 25,169 (node D) | TPOT +0.2 %, score -1.1 %, inside the ~3 % node spread | neutral | experiment, 2 benches per arm, arms on different nodes (not crossed) |
| PD 4+4 cross-node, C80, EAGLE 5/1/6 sim 3.61: llr22 vs llr21 runs | llr21 42,983, llr21r 43,716 | llr22 43,497, TPOT 16.4 ms | n/a | void: switch on, **0 decision lines** - this image keeps the class in `sglang.kernels.ops.attention.dsa.hip_gfx950.fused_decode` (before upstream 693d333), so the overlay's target never imported; llr22 counts as a third llr21 run | experiment + log read |
| PD 4+4 cross-node, C104, EAGLE 3/1/4 (K3) sim 2.99: llr42 vs llr37 / llr37r | 48,713 / 48,103 (mean 48,408), qps 3.211, decode step p50 42.4 ms, TPOT 15.0 ms | 47,674, qps 3.196, step p50 43.1 ms, TPOT 15.2 ms | **-1.5 %** score, step +0.7 ms | not kept | experiment, single run; engagement proven: "patched Gfx950FusedIndexer.run" x4 ranks, rows 4..48 -> KF, CHECK rows=48 identical 48/48 on all 4 ranks |

How large the gain could have been (inference from the kernel A/B): ~0.027 ms saved per call x 21 indexer layers =
~0.57 ms per ~40 ms decode iteration (~1.4 %, ~0.16 ms TPOT) at the scored 6-rows-per-request shapes - below the ~3 %
run/node spread, so a null result in kfc1 vs kfb3 is what the arithmetic predicts.

Why llr42 was slower: **not established** (no kernel trace of llr42). What the code and a later measurement say:
- llr42 ran EAGLE 3/1/4, so rows = 4 x per-rank batch. The integrated kernel picks the grouped logits kernel only for
  rows 36 and 48 (multiples of 6) and then groups 6 consecutive rows, which under 4 rows per request span two requests;
  the per-wave device check sends a wave to the per-row general path inside the grouped kernel whenever the rows' page
  ids differ in its page range (exact either way; code read; its speed at this shape was never measured).
- All other row counts (4..32, 40, 44) use KF's rewritten per-row logits kernel. During the upstream port (10-29) that
  per-row kernel was measured **slower than production at 30-48 rows** (logits only, 6 rows/request, 120k: 48 rows
  129.5 vs 79.1 us; 36 rows 80.9 vs 65.8 us), because KF only ever timed it at 12 and 24 rows (36/48 always went to the
  grouped kernel in the driver). The same port, before it passed rows-per-request to the kernel, was ~2 % slower e2e
  while its kernel bench said 1.36x.
- The stack itself was later reported by a teammate to garble under real acceptance (prefill PP comm overlap + decode
  custom all-reduce; second-hand, not re-checked here), and the reference pair differs by 1.25 % run to run.

### Upstream form (sglang PR #47276, opened 2026-10-29, re-engineered)

Keeps main's `logits_hist_m` for 25+ rows that are not 6-row MTP groups, uses KF's per-row kernel (`logits_hist_s`)
only for <= 24 rows, the grouped kernel (`logits_hist_grp<16,12,6>`) for 30-48 rows that come 6 per request (host passes
`rows // forward_batch.batch_size` on TARGET_VERIFY), `TOPK_G` 64 -> 48 with `prank_fit_g`. Whole call (lognormal 180k):
rows 12/24/36/48 = 1.18/1.21/1.46/1.46x vs main, weighted 104.6 -> 77.2 us (1.36x); at 120k for every request, rows
12/24/30/36/42/48 = 1.12/0.99/1.03/1.29/1.30/1.38x. e2e TP8, EAGLE 5/1/6 sim 3.61, random 120k/1k, conc 8, arms
alternating on one node: median ITL main 5.06-5.10 ms (4 servers) vs PR 4.96-5.00 ms (2 servers). Slot sets + K bytes
identical to main; unit tests 7/7. Other draft counts (e.g. 4 rows per request) and decode without MTP never group:
they use `logits_hist_s` (KF's per-row kernel) at <= 24 rows and main's `logits_hist_m` at 25+ rows, plus the top-k
change. The PR was ported from the integrated iter 4 (1748c11c), not from iter 10. Both #47276 and #45307 were still
open on 2026-11-02 (`gh pr view`).

### Status

Neutral / not kept in the PD best stack. The kernel itself is valid and exact (the 10-25 decision recorded it as a
real kernel win worth carrying, with iter 10 as the next candidate after an exactness re-check). Integrated version =
iter 4 (1748c11c); campaign best = iter 10 (8dcc5a11), never run e2e; upstream form = PR #47276 (a third version).

## Environment

- Hardware: AMD Instinct MI355X (gfx950, 256 CUs, 256 MB MALL, ~8 TB/s HBM); KF on one GPU of a lent node; e2e on
  8-GPU nodes (same-node P4D4 for kfb3/kfc1; two nodes, prefill PP4 -> decode TP4/DP4 DPA for llr22/llr42).
- KF: KernelForge f107746, `hip-fellow`, agent model passed with `--model`; campaign container image not recorded per
  campaign.
- Serving: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches; sglang tree 93034eba91, aiter 2bb549102, torch
  2.9.1+rocm7.2.0, triton 3.7.0) for the kernel A/B and kfb3/kfc1; `${IMAGE_B}` (SGLang v0.5.22-based, tree before
  upstream 693d333) for llr22/llr42.
- Model: GLM-5.2-MXFP4 at `${MODEL_DIR}`, fp8_e4m3 KV cache, DSA decode backend triton, `index_share_for_mtp_iteration`
  on, decode CUDA graphs on.
- Details: `items/env/environment.md`.

## Watch out

1. **Step share is not time share.** The operator ran in most decode steps but was ~5 % of the iteration; a 1.36x
   kernel moves the iteration by ~1.4 % at best. Compute this before the campaign (`items/command` step 0).
2. **Draft-token count is a shape parameter.** Task, driver and KF's grouping assumed 6 rows per request; the stack it
   was tried on live used 4. KF optimises only the cases the driver times; the per-row kernel lost to production at
   30-48 rows, which the driver never timed.
3. **A switch is not an engagement.** llr22 ran with the switch on and the target module absent: zero decision lines.
   Register every module path the engine has used for the class (double-patch guard) and check `-> KF` per served row
   count in the log.
4. **Integrated != best.** e2e numbers belong to iter 4; the 1.40x belongs to iter 10; the upstream PR is a third
   version with different kernel selection.
5. **Weak e2e designs.** kfb3/kfc1 on different nodes, not crossed; llr42 one run against a two-run reference whose own
   spread is 1.25 %. A per-kernel in-model profile would answer the question directly.
6. **Live CHECK is narrow.** Slot sets on the first eligible eager call (rows=48 in llr42), no K-byte check, no other
   row counts. The driver's K-byte check is the only K-write evidence.
7. **KF record hygiene.** Iteration 2's lesson field holds a safety-classifier message; iteration 3 logged a denied
   write to a protected measurement file (the protection worked). Read version notes and diffs.
8. **Lease-bound campaigns.** Segment 2 was cut by the node lease (status left "running"); judge "finished" by the run's
   own exit code, and keep campaign state on shared storage so it can resume elsewhere.
9. Simulated acceptance is speed only; no real-acceptance accuracy run with the KF fused kernel in the PD stacks (the
   PR's gsm8k smoke, main 0.953 vs PR 0.963, barely exercises DSA).

Full list: `items/watchout`.

## Open directions

- **Not measured**: the kernel at K3 shapes (rows 4..48 step 4, ~180k contexts) for iter 4, iter 10 and production -
  the cheapest experiment that would explain llr42 (driver change: rows per request as a case parameter). A graph-mode
  kernel trace of a live decode would give the fused call's in-model share and the per-kernel delta directly.
- **Not run**: iter 10 end to end; a crossed-node or replicated A/B; the PR #47276 form inside the PD stack (with 4 rows per
  request it would use KF's per-row kernel at <= 24 rows, main's kernel at 25+ rows, no grouping, plus the top-k
  change).
- **Flip conditions on a new model**: the gain grows with calls per iteration (no index sharing across MTP steps ->
  more indexer layers per step), with longer contexts (the logits node was ~70 % of the call at T36/T48 after
  iteration 2 - inference: the 73 / 98 us logits times of the KF iteration-3 lesson over the iteration-2 totals
  103 / 138 us; at 400k and 24 rows the grouped logits kernel alone won 79.9 vs 120.4 us in the PR measurements), with more draft tokens per request (more siblings per K page), and when the
  rest of the step has already been shrunk (the share rises). It shrinks with short contexts (at 120k, 24 rows was
  0.99x) and with fewer rows per request.
- **Structural alternatives** if a campaign stalls here: pass rows-per-request from the host and specialise the grouped
  kernel per draft count (the PR's route, generalised beyond 6); fold the indexer into a persistent decode megakernel
  with the sparse attention that consumes its top-k; reduce the indexer's work upstream of the kernel (with index sharing
  across MTP steps the indexer ran in 21 layers per verify here, see `pdx:index-share-for-mtp`).
- **Cheap analysis first**: `Indexer.forward_cuda` routing and `MAX_ROWS` via LSP/serena. On sglang main 3b6c28b0b9
  (2026-10-29) these live in `python/sglang/srt/layers/attention/dsa/dsa_indexer.py` (`use_gfx950_fused_indexer` set in
  `__init__`, per-call gate `_gfx950_fused_decode`, branch in `forward_cuda`). Main declines the fused path for more
  cases than the image used here (forced-unfused top-k, context parallelism, LoRA on wq_b/wk/weights_proj, index page
  size != 64, layer-split DSA pool, rows outside [1, 48]) - re-read that gate before assuming engagement; and
  `python/sglang/srt/layers/attention/dsa/gfx950_fused_indexer.py` (`MAX_ROWS = 48`, `Gfx950FusedIndexer.run`); the
  move from `python/sglang/kernels/ops/attention/dsa/hip_gfx950/fused_decode.py` is `git show --stat 693d333306`
  (#45112). Then `find_spec` of both module paths in each target image; `gh pr view 47276 -R sgl-project/sglang` /
  `gh pr view 45307 -R sgl-project/sglang` for the current upstream kernel selection; `gh pr list -R
  sgl-project/sglang --search "gfx950 indexer MTP"` for newer work; the served per-rank batch histogram and
  draft-token count of the stack you will A/B on.

## Related

- `handoff:kf-campaign-indexer` (the sister campaign whose engagement gap at rows <= 48 motivated this one),
  `handoff:kf-overlay-integration` (overlay in full), `handoff:kf-campaign-sparse-mla`, `handoff:kf-campaign-moe-mxfp4`,
  `handoff:kf-campaign-dcp-indexer` (another synthetic-vs-served shape lesson), `handoff:workset-glm52-decode`,
  `handoff:profile-e2e-live-server`, `handoff:kernel-profiling-overview`.
- `pdx:kf-decode-overlay`, `pdx:kernels`, `pdx:decode-step-anatomy`, `pdx:index-share-for-mtp`, `pdx:mtp-depth`,
  `pdx:measurement-discipline`, `pdx:sim-acceptance-waiver`, `pdx:best-stack-garble`, `pdx:case-llrepro-48k`.

## Sources

- Kernel catalog (Infera PR #221, open): `kernels/fused_indexer/kernel.json`; run records `kf-fused_indexer-iter0{01..10}`,
  `target-v0522-fused_indexer`, `e2e-kfc1-A{1,2}`, `e2e-llr22-c80`, `e2e-llr42-c104`; campaign records
  `campaign_config.json`, `best_result.json`, `forge_result.json`, `experience.jsonl`, segment records `3f4235fe` /
  `c26680d9`, `best/iter_004/{publication.json, validation.txt, forge.patch}`, iter-4 and iter-10 sources.
- Task files `tasks/fused_indexer/{program.md, campaign.env, driver.py}`.
- Pack-up kf-dcp-and-fused-indexer (2026-10-25): README (results table, "Why", "kept as a valid result"), notes §1/§4,
  REPRODUCE §1-2, environment, `results/summary.tsv`, `results/fused_indexer_kernel.v0522.fik.log`.
- Pack-up llrepro-ppcomm-c88 (2026-10-25): README (llr21/llr21r/llr22 table). Pack-up llrepro-garblefree-sweep
  (2026-10-28): README part 1 (llr37/llr37r/llr42), `OPT_LEDGER.md` rows 22 and 42, `kfov_fused/{__init__.py,
  module_path_alias.diff}`, `results/llr/llr42-c104/{decode.keylines.txt, runtime.env}`.
- Upstream PR notes (2026-10-29) §2/§4 and the PR body of sglang #47276.
- Research notes T5 (kernel catalog) §3, §5, §6 and T6 (lessons of the KF work) §3.2, §3.4, §3.6, §4.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `MIGRATION.md` (private cross-package symlink replaced with the published Forge reference).
- `current_forge.sh` (private cross-package symlink replaced with the published Forge reference).
- `items/code/fused_indexer.kf-iter4-1748c11c.forge.patch` (unreleased historical overlay, diff or raw log).
- `items/code/module_path_alias.diff` (unreleased historical overlay, diff or raw log).
- `items/code/task/campaign.env` (campaign-site environment snapshot; published environment and run evidence retained).

## Archived source excerpts

The following original Python source is retained as text. In the historical
command its original path ends in `.py`. These files need the original engine
and driver environment or are code excerpts rather than standalone tools. Use
the active task packages for a new run.

- [`items/code/task/driver.py.txt`](items/code/task/driver.py.txt)
