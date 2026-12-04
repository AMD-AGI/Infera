# Indexer round 3 steering: dsv41_indexer_decode (DSA FP4 MQA logits + top-512 / candidate blocks, gfx950)
Start = round-2 HEAD 607d64c (rebuilt run, data/idx is a symlink; NOT the r2a_gitdata run). Measured vs the ORIGINAL
production incumbent, same sealed workset, gate 20 dB, correctness by worst-row recall >= 0.99. Goal: bins S and M >= 2x
(target bins = running/rank 1-20 (S, R6-R120) and 21-40 (M, R144-R240)); every case >= 1.0x. [INF] = inference.
Paths: R = yihou/dsv41_decode_kf_20261202/; FX = R/research/round3_refs/r2_forge_results/runs/dsv41_indexer_decode/engine/
forge_experiments; AN = FX/analysis/607d64cd71a28f8e64b8a4daf938cf6cb47c310e/generation-001/report.md;
RM = R/dsv41_decode_kf_20261202.packup_20261204/parts/4_forge_r2/results/remeasure_final/dsv41_indexer_decode_607d64cd71.json.

## 1. Goal and where the time is now (sealed re-measure, RM; FINAL.log line 5)
- Round-2 HEAD vs original: S 1.2239x (min case 1.0354), M 1.3162x (min 1.0973), noise floor 1.0678. Far from 2x.
- Kinds (w = calls/step): page8 w4 = layers 24-36, plain w3 = 2/8/14 (width L/2), source w1 = 20 (width L + 2048-block
  pick). R = 6B. L ~8.5k (unfiltered graph), 131k, 307k.
- Weighted candidate time (sum w*cand_us, RM): bin S page8 1292 (38%), plain 1416 (42%), source 649 (19%);
  bin M page8 417 (46%), plain 334 (37%), source 160 (18%). Per-kind speedup S: page8 1.177, plain 1.135, source 1.512;
  M: page8 1.404, plain 1.117, source 1.503. => plain and page8 are 80%+ of the time AND the weakest.
- Weakest cases (RM): page8 L131k/307k R6-R24 1.035-1.068x (15.0-21.0 us, flat in L: 16384-candidate rows);
  plain L65k R24-R120 1.08-1.10x (29-57 us); plain L4.3k (L/2 of 8.5k) all R 1.065-1.118x (12.3-17.9 us);
  page8 L8.5k R24 1.058x. Strongest: source L8.5k 1.52-1.75x, source L131k R72 1.62x.
- L dependence (RM, R6): plain 12.5 / 21.7 / 26.5 us at L/2 4.3k / 65.7k / 153.6k; source 9.7 / 33.5 / 42.4 us;
  page8 11.3 / 15.2 / 15.1 us (L-independent above the 16,384 switch).
- Split (AN sec.0, 5.2): selection (top-k v2 + Triton glue) = 1022 of 1885 us kernel time (54%), >= logits in 46/63
  cases; top-k v2 code UNCHANGED since round 1 (883 -> 879 us). Logits large shapes (T>=48, L>=65k) already 3.6-4.1 TB/s
  = 77-89% of 4.6 TB/s copy rate. Top-k v2: 6.3-10.5 us at <=16K rows; 16.4-24.8 split pair (G2a plain-long T<=24);
  25.6-26.2 one-block-per-row (G2b T>=48); G4 source post-logits chain 28-35 us flat (gather 4.1-5.4 + map 4.0-4.3).
- E2E (lead): c320 all overlays: D step -9.1% (1-20), -11.1% (21-40); tool3 LOO B32 L128k indexer 0.22 ms/step.

## 2. Round 2 kept / failed (FX/candidates/index.jsonl, FX/../../logs/forge.log; patches R/forge/final_r2_20261203/...)
Driver score = UNWEIGHTED mean case speedup vs round-2 start 6b6e908 (round-1 best); baseline 0.0316 ms.
- KEEP e07b5bd iter1 1.0453: logits epilogue `_relu` = one v_max_f32 (was x+|x| -> v_and+v_pk_add) + head sum as one
  `_dot_chain` asm; hot-loop VALU -18..-25%, s_nop 334 instr -> 21 cycles; logits -12..-22% on multi-row waves, <=3% on
  1-row waves (AN sec.0.2, 3.1). Epilogue now at its 2-VALU/element floor.
- KEEP 6a40c05 iter4 1.0483: plans - plain R96/R120 L65k 6->3 rows/wave depth 3 (R96 logits -22%); page8-cand R144
  2304->2016 WGs (-3.4%). Rejected inside: 12 waves @256 WGs (2-5% slower); paired-row v_pk head sums (<=1%/slower).
- KEEP 607d64c iter6 1.0721: `static_work` (skip length read/choose_work/LDS exchange/barrier before first keys when
  one M tile per sequence); fixed 0.3-0.9 us/call (G1 R6 5.5%, G4 R120 0.4%), off for page8-cand (AN sec.3.1).
- REVERT iter2/3 (+0.15%, below bar): logits head_sums/_dot_chain/reduce/w_lane. iter5 (-0.015%): G6 depth 3 +
  deep-only page-64 build (depth axis closed).
- NO_CHANGE iter7 (FX/lessons/iter_007.md): fused Triton `_select512_rows` for G6/G4 = 74.9-156 us vs 15.4-104 us
  (Triton block-wide histogram/sort too slow, best STOP2 16.8 us); `_GATHER_BLOCKS_PER_PROGRAM` 128/64/32 = noise;
  `_PAGE8_GROUPED_MIN_SEQS` 4->1 slower (11.4->13.8 us). Untested claims left open: `tl.topk(bm,512)` threshold;
  `plan_topk_v2` static_threshold effect on gfx950.
- Rejected (AN 5.1/5.2): MFMA/bf16 head sums (recall 0.986/0.992); top-k row split at T>=96 (37-74 vs 26.7 us).
- Selection lane: no kept result all round (iter4 plan) -> round 2 moved only logits; the 54% selection half is untouched.
- r2a_gitdata_1725 (first attempt): iteration 1 lost ALL 3 lanes to `git diff --name-only -z` timeout 300 s (chain data
  tracked in git). Fixed: data/idx is now a symlink to node-local data. Iter1 lane 1 of the rebuilt run was lost to
  WorkspaceSafetyError (protected scripts' __pycache__ changed): set PYTHONDONTWRITEBYTECODE=1 [INF]; do not call
  forge_driver.py directly (in-session gate DENY: use forge_lane_driver.py).

## 3. Ranked next directions (sealed weight x weakness; the driver's UNWEIGHTED mean puts G4 source at 36%, AN sec.7)
1. Page8 (layers 24-36, G5 L8.5k + G6 page8-cand L>=131k): w4, 38-46% of bin time, weakest cases 1.035-1.07x.
   G6 chain = per-row-walk logits 4.4-23.1 us + top-k v2 9.4-12.4 + `_map_compact_selection_kernel` 4.0-4.2 (AN sec.3).
   (a) fold the map into the selection epilogue (raw = ids[j//8]*8 + j%8); (b) a HIP/FlyDSL one-block top-512 over the
   16384-wide compact row (NOT Triton: iter7 negative) - refs: aiter #8877 one-block kernel for 8193..20000 planes
   (per call 16.6-23.1 -> 11.8-17.5 us vs aiter's old kernel, vs our v2 [ND]), DeepSelect e90f113 (read-only mount
   /shared_nfs/yihou/dsv41_decode_kf/refs/DeepSelect; port the algorithm to wave64, not CUDA code);
   (c) walk latency: 1 WG/row depth 2 is gather-bound; 2 rows/wave or union of a request's 6 rows. Est 3-5% wtd (AN 6).
2. Plain (layers 2/8/14, G1/G2a/G2b): w3, 37-42% of bin time, 1.07-1.20x. Top-k 16.4-26.2 us flat = 37-74% of the
   long call. Turn on 8-key block maxima in the plain logits epilogue (`block_max` exists), threshold + compact, then ONE
   small top-512 launch; also shrinks plane bytes (the last logits lever at G2b). Est. 6-11% weighted if fused (AN sec.6).
   The 128k/300k lever. Refs: round-2 brief items 1/3/4 (AKLR top-512, sglang #38583 hist epilogue, aiter #8560 tau).
3. Short rows (unfiltered graph, L <= 16384: G1/G3/G5, 30 cases, ~30% weighted): top-k 6.3-10.5 us = 39-68% of a
   9.7-24.4 us call. A <=12K-key fp32 row (<=48 KB) fits LDS: score + select 512 + write indices in one launch, or a
   custom top-512 under the v2 floor. Est. 5.6-11% weighted (AN sec.6). Gate by width/rows (sglang #43643 fused path
   was +17..25% SLOWER at 4k x 48 rows).
4. Source (layer 20, G4): collapse gather -> top-512(16384) -> map into one launch, then fold the 2048-block pick
   (5 -> 2-3 launches; -8..-15 us/call; only 2-3.8% weighted). Already 1.27-1.75x.
5. Small-T fixed cost (kernarg preload 0 everywhere; ~1%). Closed: head-sum VALU, static_work, depth, WG/rows knobs.
[INF] S 2x needs weighted cand 4109/2=2055 vs 3357 now (-39%): only selection fused/removed on page8 AND plain gets there.

## 4. INTEGRATION CONTRACT (R/forge/ab_overlay5/_ov_indexer.py, R/forge/ab_overlay5q/sitecustomize.py)
- Entry file `indexer_decode.py` (checkout root). Shim loads it via sitecustomize `_load_entry` (exec as `_kfov_indexer`
  from $KFOV_ROOT/src/dsv41_indexer_decode/); `_check_commit` requires the COMMIT file to name the new HEAD (_EXPECT).
- Module level must keep: `_install_checkout_modules(names)` (meta-path finder, raises if a name was imported earlier,
  asserts each resolves under the checkout); `_fp4` = sglang.kernels.ops.attention.dsv4.fp4_indexer_hip, `_cb` =
  ...dsv4.candidate_blocks_hip; `_FN` dict with keys aiter_fp4_paged_mqa_logits, topk_transform_paged_hip,
  select_candidate_blocks_hip, topk_within_candidate_blocks_hip, topk_within_candidate_blocks_page8.
- `entry(chain) -> list`: chain = {"logits": {"fn","args","kwargs"}, "consumers": [{"fn","args","kwargs","mutated"}]},
  "__LOGITS__" placeholder. Shim calls E.entry(chain) ONLY for the source layer (idx_source), with logits kwargs only
  (q_fp4, q_scale, k_payload, k_scale, weights, page_table, c4_seq_lens, weight_scale, page_table_bucket, is_decode,
  decode_workspace, page8, rowgroup_table_columns), consumers select_candidate_blocks_hip(__LOGITS__, seq_lens,
  topk_blocks=2048, block_size=8) and topk_transform_paged_hip(__LOGITS__, seq_lens, page_table, page_indices,
  page_size, raw_indices) positional. The shim wraps `E._FN["select_candidate_blocks_hip"]`: entry must call it EXACTLY
  once per chain and it must return a CandidateBlocks (block_size 8). Outputs in place: page_indices/raw_indices over
  all 512 columns, valid first, -1 after, rows unordered.
- plain / page8 / reindex / identity layers do NOT go through entry: the shim calls the production body, which calls
  the module functions by name. `_check_bindings` requires the site's aiter_fp4_paged_mqa_logits and the four cb
  functions to BE the checkout's objects. => page8/plain gains must live inside those module functions (same names
  and signatures), not in entry-only fusions.
- Keep `_ROWS_PER_REQUEST` (both modules) with semantics `rows % _ROWS_PER_REQUEST == 0` = 6-row request groups; the
  shim sets it to 2**40 for orig/extend calls; every 6-row fast path must key on it.
- New modules: only via EDITABLE_SOURCES.json + the entry's `_install_checkout_modules` tuple (sitecustomize EDITABLE
  must then list them: isolation check (1) fails on any unlisted module loaded from the checkout). Keep prefixes
  disjoint from other ops: mhc sglang.kernels.ops.layernorm.{rmsnorm_fake_quant_amd_gfx95,mhc_boundary_hip};
  smla aiter.ops.triton._gluon_kernels.gfx950.attention.sparse_mla, aiter.ops.triton.attention.pa_decode_sparse,
  sglang.kernels.ops.attention.sparse_decode_reduce_hip; gemm aiter.ops.triton.{_triton_kernels.,}gemm.basic.
  gemm_afp8wfp8; moe aiter.ops.flydsl.kernels.{mixed_moe_gemm_2stage_common,mixed_moe_gemm_2stage,mxfp4_gemm2},
  aiter.fused_moe. The JIT HIP top-k .cuh is NOT in the checkout: a new HIP kernel must be source inside the checkout,
  JIT-built at import/first call, warmed before graph capture; no build step outside the checkout.
- FlyDSL cache keys on kernel name + manager key (sitecustomize l.400): new kernels need distinct names/keys [INF].
- NEVER commit chain data: data/idx is a symlink to node-local data; do not replace it with files (r2a lost its lanes
  to git timeouts on tracked data).

## 5. Do not regress
- Prefill/extend (idx_extend, 8 layers x E fwds, HITS_EXPECTED.md l.33) and all orig routes (pure decode, other draft
  widths, padded rows) run the guarded production body BUT with the commit's module code (_ov_indexer.py l.41-43,
  198-201): any new path must fall back to the original algorithm when not (target-verify, 6 rows/request, page-table
  row per request) - outputs identical to the image on those shapes.
- Draft: DSpark draft (compress_ratio 0) has no indexer (_ov_indexer.py l.18-19); touch nothing there.
- Coverage (R/forge/ab_overlay5/HITS_EXPECTED.md l.9,32): filtered graph (L=131072) = 1 source + 3 plain + 4 page8;
  unfiltered (L<=16384) = idx_plain on all 8 layers. Shape-only gates, no env/host sync, replay == eager, all >= 1.0x.
