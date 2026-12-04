# smla round 3 steering (dsv41_sparse_mla_decode; start = round-2 HEAD 7c59eef; score = vs ORIGINAL incumbent, gate 25 dB)
Paths rel. to yihou/dsv41_decode_kf_20261202/: R2 = research/round3_refs/r2_forge_results/runs/dsv41_sparse_mla_decode/engine/forge_experiments;
AN = R2/analysis/7c59eef27065776c35e14a0da638915865c48df8/generation-001/report.md; FM = dsv41_decode_kf_20261202.packup_20261204/parts/
4_forge_r2/results/remeasure_final; OV = forge/ab_overlay5; SRC = OV/root_r2/src/dsv41_sparse_mla_decode. [LEAD] lead's first-hand; [INF] inference.

## 1. Goal and where the time is now
- Goal: >= 2x per bin vs the original incumbent, every case >= 1.0x. Bin S = B 1-20 (T 6-120), bin M = B 21-40 (T 132-240), T = 6B.
- Sealed re-measure of 7c59eef (FM/FINAL.log, FM/dsv41_sparse_mla_decode_7c59eef270.json): S 1.4483x (min 1.2475 @T120),
  M 1.5335x (min 1.4776 @T180). Reaching 2x needs a further ~-28% (S) / ~-23% (M) of candidate time [INF: 1.4483/2, 1.5335/2].
- Per case (orig -> now us, speedup; FM json): weakest S = T96 34.85->27.25 (1.28), T108 35.12->28.05 (1.25), T120 35.32->28.32
  (1.25); weakest M = T180 63.64->43.07 (1.48), T192 64.28->43.39 (1.48), T156 63.07->42.04 (1.50), T168 63.51->42.34 (1.50),
  T240 69.27->44.47 (1.56). 2x targets: T120 <= 17.7 us, T192 <= 32.1 us, T240 <= 34.6 us. Sums now: S 273.8 us, M 291.9 us.
- [LEAD] e2e c320 all overlays on D (k5q182 vs k5a182): D step median -9.1% @run/rank 1-20, -11.1% @21-40, -0.4% @41-64.
  tool3 leave-one-out @B32: smla 0.71 ms/step (2nd; mhc 0.73, gemm 0.56, indexer 0.22, moe 0.19, topk 0.12).
- Coverage (OV/HITS_EXPECTED.md): 38/40 layers x 6 verify fwds; B8 (T48) TABLE route; B32/B40 (T192/T240, also T180) GENERIC
  (untuned). Layers 0,1 (SWA-only) and 3 draft stages (T = 5B) run the
  ORIGINAL body - which still executes this checkout's kernel modules (OV/_ov_smla.py:21-24).
- Profile at 7c59eef (AN s1, s4.0, 21/21 cases on own counters): one dispatch per case, latency/serialization-bound everywhere:
  MFMA 2.5-21% busy, VALU 18-33%, fabric reads <= 0.94 TB/s, stall pool 50-77%, co-exec/MFMA 0.02-0.11. BLOCK_M=64 tile chain
  (dequant -> LDS store -> barrier -> QK -> cross-warp max/sum -> exp -> PV) ~7.4K cycles/tile ~= SUM of MFMA ~2K + VALU ~1.7K
  + LDS ~1.2K: serialized by one KV LDS buffer and 4 s_barrier per tile (AN s4.2). T180-T240 instruction counts identical to
  round-1 best a7c002f (AN s4.4): round 2 did not touch them.
## 2. Round 2 (a7c002f -> 7c59eef = 1.027x mean-case; R2/best_result.json, R2/experience.jsonl, R2/lessons/*.md)
KEPT (cum. mean-case speedup after the iter):
- iter1 XCD remap on 64-head split grids T42-T120 (1.0052; L2 hit 18->41% @T120, SE-busy unchanged, AN s4.2); iter2 slot ids before Q (1.0066).
- iter5 DSV4 walk path extended to BLOCK_M<64 (+ LDS pad for 16-head tiles, AN C6): T6 bank conflicts 41.5->30.0% (1.0129).
- iter6 ROW_CROSS stream-K (runs of L tiles crossing rows, in-launch last-arriver merge) at T132/T144 L=6: T132 -9.4% (1.0217).
- iter7 uniform-row constants T6-T36, T132-T168 (1.0245); iter8 RC L=7 @T156/T168 (~-1%) (1.0270); + select-free fold merge (AN C5).
DISCARDED (measured, single-config driver runs unless noted):
- Lazy rescale tau=16 (iter3): every 64-head case ~4% slower (T240 44.5->46.4 us); VGPR 236->248.
- Split plans T132-T240 (iter3): 2 splits/64h T144 50.6, T240 54.9 us; 2 splits/32h T144 59.5; 1 split/32h or 16h T132 62.4/59.8
  vs incumbent 1 split/64h 41.8-44.4 us. Split +-1 at T6/T12/T36/T48/T72/T96: all slower or tied (lessons/iter_003.md).
- ROW_CROSS at mid T (iter8): L=3 @T72 30.2 vs 23.6 us; L=4/5 @T96 31.5/29.6 vs 27.4. L=8 @T180/T192 +5.2/+5.5% (AN s4.5).
  rc:10 (no cuts) is +3% vs plain (T132 43.15 vs 41.93, T240 45.94 vs 44.47): base penalty = 254 VGPR, 4x-unrolled loop,
  uncached Q, barrier + LDS realloc per sub-row (AN s4.5).
- Distributed RC merge (iter8): v1 T132 64.5 vs 38.2 us; v2 within noise; G3 L=7/8 slower than last-arriver.
- Dequant chunk 32/64/128 flat; inline-asm dequant T240 45.02 vs 44.37; 4/16 warps/64-head prog T240 94.9/129.0 us.
- iter4 RC T132-T192 + PREFETCH@T12 (1.00683 < gate); iter9 PREFETCH=2 double-gather (1.02723, noise vs 1.02700);
  iter10/12 next-segment id hand-off NXT (1.0243/1.0239); iter11 per-program RC atomic arrive (1.0265).
- iter12: Q_CACHE=.cg, XCD remap on RC launch (T132 39.21 vs 38.16), hand-off in 64-head split programs: worse; BLOCK_K=32
  @BLOCK_M=16 SNR 9.21 dB / CompilationError; BLOCK_K=128 OutOfResources (215,296 > 163,840 B LDS).
- Never built (plans cut by budget): flat-tile-stream ROW_CROSS (iter12 step 1), hiding dequant under PV (iter8 step 2),
  explicit P buffer / register dequant (iter3 R2b/R1), fp8 QK probe (iter12 D-B). These are the open structural levers.
## 3. Ranked next directions
1. Overlap the per-tile chain in BLOCK_M=64 programs (AN s5 D2): 17 cases, 91% of summed latency (T24-T240 incl. ALL of bin M).
   Evidence: tile ~= sum of phases, co-exec/MFMA 0.09-0.11, stall pool 50-59% (AN s4.2, s5). Analytic est. -15..-25% on those
   cases; perfect MFMA/VALU overlap alone ~-15..-19%. It is the only listed lever whose estimate covers the M gap (-23%) [INF].
   Means: double-buffer KV so tile t+1 dequant/store runs under tile t MFMAs; fewer cross-warp exchanges (deferred row max,
   4x2 warp grid). Budget: 64-head kernels already use 145,536 B LDS of 163,840 and 240-254 VGPR (lessons/iter_012.md D-C) ->
   no room for a 2nd 64 KB bf16 tile; stage KV as fp8 + e8m0 (32 KB/tile, 2 buffers = 64 KB) and dequant on the LDS read [INF].
   Verify: co-exec/MFMA up (pmc g13), SE-busy/tile down from ~7.4K.
2. Per-shape plans for T180/T192/T240 (B30/B32/B40, GENERIC route today, untouched since a7c002f). With the current knob set
   they are exhausted (split plans and RC L=8/10 all slower, s2). Route: after direction 3 removes the RC base penalty
   (~1.3 us) + cut overhead, RC L=8 at T180/T192 is est. ~-6 us each (-14%) (AN s5 D1). T240: 240 rows < 256 CUs, 10 tiles/row
   -> RC gives <= ~1 tile/row [INF]; T240 needs direction 1. When a plan wins, add the row count to _SPLIT_PLAN / _ROW_CROSS /
   _UNIFORM_ROWS: the shim then moves it from generic to table automatically (OV/_ov_smla.py:41-47).
3. Remove the ROW_CROSS cut overhead (T132-T168; AN s4.1, s5 D1): fixed cost per program ~22K -> ~41.5-42.8K cycles; every
   row cut into 2-3 pieces, 64 KB bf16 partial per piece (writes 29-36 MB vs 9-11 MB output), serial .cv merge.
   Est. -18..-21% on T132-T168. Means (AN s5): defer the merge (store A, go on to B, tickets at end, last arriver merges in piece
   order); one flat tile-stream loop, Q cached once per row, <= 240 VGPR; batch the merge loads; prefetch row B ids/Q/first
   gather under row A last tile; choose cuts aligned to rows or the 2|8 SWA/top-k boundary.
4. Bin S tail T96-T120 (S min case; 2 splits, 64h, XCD remap, fold): direction 1 applies (G2); plus shorten the fixed
   split/fold chain (AN s5 D3, est. 1-2.5 us/case): first gather before Q staging, overlap partial store -> ticket -> merge with
   the last tile, one pipeline fill (SWA + top-k as one tile stream).
5. T6-T30: <=128-VGPR 16-head variant, 2 programs/SIMD (now 232-264 VGPR, occ 1, MFMA 2.5%, stall 77%; AN s4.3 D4).
Do NOT: more L2 locality work (T120 L2 hit +23 pts gave 0 time), more splits beyond one 64-head program per CU, FP8 MFMA for PV
(V scale varies along the reduction axis), BLOCK_M=32 at T>=132 (+50%), longer RC runs before direction 3 (AN s5).
Rows outside the 21-row workset (e.g. T54) take the ORIGINAL route on this checkout's code (OV/_ov_smla.py:69); not a target.
## 4. INTEGRATION CONTRACT (overlay shim OV/_ov_smla.py + sitecustomize forge/ab_overlay5q/sitecustomize.py; breaking = e2e unusable)
- Entry file name `sparse_mla_decode.py` in the run dir `dsv41_sparse_mla_decode` (sitecustomize _RUN :63, _entry_path, _load_entry
  execs it as module `_kfov_smla`). Keep `entry(q, k_cache, indices, attn_sink, softmax_scale, extra_k_cache,
  extra_indices_in_kvcache, topk_length=None, extra_topk_length=None)` -> [b, s, 64, 512] (workset driver, SRC/sparse_mla_decode.py:104).
- The shim does NOT call entry(). At install it reads these entry-module attributes (OV/_ov_smla.py:41-47, 99-100):
  `E.pa_decode_sparse`, `E.gfx_sparse_split_reduce`, `E._SPLIT_PLAN`, `E._ROW_CROSS`, `E._UNIFORM_ROWS`. Keep all five names.
- Table API (re-implemented in commit_kwargs, OV/_ov_smla.py:72-89, must stay byte-equal to entry()):
  `_SPLIT_PLAN[n] = (kv_splits:int, combine:"aiter"|"sglang", gfx950_block_m:int|None, gfx950_split_long_last:bool, fold:bool,
  gfx950_xcd_remap:bool)`; skip_reduce = combine != "aiter"; fold -> gfx950_fold="selfreset";
  `_ROW_CROSS[n] = L:int` -> gfx950_row_cross=L, gfx950_block_m=64, skip_reduce=False; `_UNIFORM_ROWS` frozenset ->
  gfx950_uniform_rows=True only when idx numel == n*128 and extra numel == n*512. Keys are T, applied only when h == 64.
- Generic API: rows in the 21-row workset but in no table get `pa_decode_sparse(q3, cache, idx, indptr, attn_sink, softmax_scale,
  skip_reduce=True, extra_cache=, extra_indices=, extra_indptr=, gfx950_uniform_rows=False)` - i.e. aiter's default heuristic
  (_dsv4_block_m, SRC/aiter/ops/triton/attention/pa_decode_sparse.py:674). All keywords used: kv_splits, skip_reduce, extra_cache, extra_indices, extra_indptr, gfx950_block_m,
  gfx950_split_long_last, gfx950_fold, gfx950_xcd_remap, gfx950_row_cross, gfx950_uniform_rows (pa_decode_sparse.py:90-122);
  returns a tensor, or (part_acc, part_m, part_l) when partials are handed out.
- `gfx_sparse_split_reduce(part_acc, part_m, part_l, attn_sink, out_dtype, inv_rope=None)`: production passes the model's
  inv_rope (OV/_ov_smla.py:138) though the workset measures None -> keep the INV_ROPE path correct and keep retired-split
  masking (m=-inf, l=0, part_acc unwritten). Non-tuple output gets a separate inverse RoPE (:139-140).
- A NEW per-shape knob is invisible to the shim unless it is encoded in the three tables above or decided inside
  pa_decode_sparse from (num_queries, heads, ...). Prefer the latter; if a new table/kwarg is unavoidable, name it in the
  commit message so the lead extends the shim. Warm any new key outside graph capture (AN s5; _uniform_indptr caches only
  outside capture, SRC/sparse_mla_decode.py:94-101).
- Modules: keep the `_install_checkout_modules((...))` pattern (SRC/sparse_mla_decode.py:23-46: meta-path finder, refuses if a
  module was imported first, asserts resolution under the checkout). Editable set today (sitecustomize EDITABLE["smla"] :73):
  aiter.ops.triton._gluon_kernels.gfx950.attention.sparse_mla, aiter.ops.triton.attention.pa_decode_sparse,
  sglang.kernels.ops.attention.sparse_decode_reduce_hip. A new module must be added to that list AND to EDITABLE_SOURCES.json
  (owner/rel/sha256); sitecustomize _verify_isolation raises on any other module loaded from the checkout (lead extends EDITABLE).
- Must stay disjoint from the other ops' editable modules (EDITABLE :67-78): mhc sglang.kernels.ops.layernorm.{rmsnorm_fake_quant
  _amd_gfx95, mhc_boundary_hip}; indexer aiter.ops.flydsl.kernels.mqa_logits.{pa_mqa_logits_fp4, pa_mqa_logits_fp4_rowgroup},
  sglang.kernels.ops.attention.dsv4.{fp4_indexer_hip, candidate_blocks_hip}; gemm aiter.ops.triton._triton_kernels.gemm.basic
  .gemm_afp8wfp8, aiter.ops.triton.gemm.basic.gemm_afp8wfp8; moe aiter.ops.flydsl.kernels.{mixed_moe_gemm_2stage_common,
  mixed_moe_gemm_2stage, mxfp4_gemm2}, aiter.fused_moe. Do not import any of them at entry import time beyond what 7c59eef does
  (load order mhc -> indexer -> smla is fixed, sitecustomize :25-35).
- No build steps outside the checkout (Python/Gluon JIT only; no .so, pip, image edits). COMMIT/_check_commit: lead updates.
## 5. Do-not-regress (paths the workset does not score but production runs on THIS checkout's modules)
- Draft stages (SWA-only, T=5B, 9 hits/process) and layers 0,1 (SWA-only, T=6B, 12 hits): original body + this checkout's kernels.
- n >= 1024 prefill path (smla_orig_big; entry forces kv_splits=1, hip_flash_mla.py:13) and rows > 240 (running/rank 41-64, e2e
  -0.4% [LEAD]) -> aiter heuristic on this checkout's code. Gate changes on has_extra / table flags so these stay
  instruction-identical, or self-check T in {5B,6B} SWA-only + one n>=1024 case vs the image [INF: workset has neither].
- Correctness: 25 dB gate, fixed-order deterministic merges, -1 index entries handled (has_invalid knock-out not shippable).
