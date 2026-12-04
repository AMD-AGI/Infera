# Sparse MLA round 2 steering (pa_decode_sparse Gluon `_sparse_mla` + `_gfx_sparse_decode_reduce`, gfx950)
Round 1 independent re-measure: 1.34x (bin S, B 1-20, T 6-120) / 1.38x (bin M, B 21-40, T 126-240). Goal >= 2x per bin.
Non-regression: every case >= 1.0x vs the incumbent pair (kernel + reduce), no exceptions. Sources: round2_refs/smla_refs.md + smla_review.md.
Shape: q [T,64,512] bf16, T = 6B, SWA 128 + extra 512 keys/row, DSv4 584 B fp8 record, 256-slot pages in both pools.

## Targets (incumbent per call [I: HOT_OPS family ms / 40 calls, incl. reduce]; 2x = target)
- B8 (T48) ~28 us -> <=14 us; B16 (T96) ~37 -> <=18.5 us; B24 (T144) ~66 -> <=33 us; B40 (T240) ~74 -> <=37 us.
- Calib anchor: 71.7 us median per `_sparse_mla` call at bs37 (HOT_OPS.md:76-78).

## Read first (all MIT)
1. Incumbent + split/launch logic, aiter main 826369e9a (pa_decode_sparse unchanged since our 581579ab):
   git clone --filter=blob:none --sparse https://github.com/ROCm/aiter && cd aiter && git checkout 826369e9a &&
   git sparse-checkout set --no-cone 'aiter/ops/triton/attention/*sparse*' 'aiter/ops/triton/_gluon_kernels/gfx950/attention/*' 'aiter/ops/sparse_mla.py' 'csrc/kernels/mla/fp8/*'
   - pa_decode_sparse.py :627-642 split count `min(cta_cap, tiles, _MAX_SPLITS)`; :661-676 `_dsv4_block_m` (64 only when rows
     fill a CU round: never at T<=240); :879-896 heads_blocks / BLOCK_M override; :996-1010 gfx950 grid
     (num_queries, grid_splits, heads_blocks) with XCD remap of a row's head blocks onto one XCD. BLOCK_K is fixed 64 (:771).
2. ROCm/aiter PR #5736 (closed, `gh pr diff 5736 -R ROCm/aiter`): `_decode_num_splits_occ`,
   splits = min(cta_cap, tiles, max(wave_cap, tiles//4)). DSv4.1 shape (16 heads, SWA 128 + top-k 512): +15.6% @36 q, +16.3% @48,
   within 2.5% of a per-point kv_splits sweep, worst -1.0%. [I] at 64 heads base_wg = 4T < 256 for T <= 63, so bin S hits this branch.
3. AKLR FlyDSL DSv4 extra-512 decode (main 7ce3f94), the only reference built for our 584 B record + SWA/extra walk + sinks:
   git clone --filter=blob:none --sparse git@github.com:AMD-AGI/AKLR && cd AKLR && git checkout 7ce3f94 &&
   git sparse-checkout set --no-cone 'aklr/plugins/aiter/provider/mla/impls/flydsl/*n_extra_indices512/*' 'harness/skills/kernel-optimization-book/cases/mla_sparse_fp8_kv_pool.md'
   Source is embedded in e80a8786cd629998.json; extract with
   python3 -I -c "import json,sys;[open(s['path'],'w').write(s['content']) for s in json.load(open(sys.argv[1]))['kernel']['sources']]" <json>
   - kernel.py `part_kernel` :128, QK mfma_f32_16x16x32_bf16 :274, PV via LDSReadTrans16_64b :319-330, `comb_kernel` :374;
     case page :80-83 one-wave vs 4-wave combine. Fixed 32-key slots per segment: 4 (SWA) + 16 (extra) CTAs/row.
   - Measured 14.5 us @1 row, 15.6-16.0 @8, 19.5-20.9 @16, 27.5-28.5 @32, 44.6-46.1 @64, 74.1-76.9 @128 rows (2.8-5.1x vs TileLang,
     NOT vs our incumbent; lengths uniform in [0,width], i.e. half-full on average).
4. AKLR PR #87 (open, head d582048fd7), same baseline family/layout/heads: `git fetch origin pull/87/head && git checkout d582048fd7`,
   then `git ls-tree -r --name-only HEAD | grep 6b4632e91f0337e0` (sources kernel.py + sparse_mla.py, same extraction).
   kernel.py:50-66 head selector, sparse_mla.py:42 `_remap_xcd`. 1.02-1.41x on 72..3968 rows; LOSES 0.47-0.93x where stock splits
   KV (small batches) - those Points were dropped. Only 8 of 42 Points <= 120 rows, none < 72.
5. ROCm/aiter PR #6037 (merged 91a2eabd7, not in our image): aiter/ops/sparse_mla.py, csrc/kernels/mla/fp8/{small.cu,rotating.cu,
   streaming.cu,pv_pipe.cuh}. +10-49% vs aiter Gluon sparse_mla fwd (Q8 16.4->14.9 us, Q64 47.0->40.1, Q256 119->94); no e2e gain.

## Port to our shapes
- Small-T split-K (bin S): occupancy-bounded split count (#5736) and/or FlyDSL-style fixed key slots per segment so T 6-120
  fills 256 CUs. This is exactly where #87 lost; do not drop these cases.
- One KV gather + UE8M0 dequant per key tile shared by all 64 heads (FlyDSL). Incumbent runs heads_blocks CTAs per row that each
  re-gather (XCD remap only shares L2). [I] re-gather cost not measured: profile bytes/CU-time before committing to it.
- Single launch for partial + combine where splits are few (#87 idea); one-wave combine trade-off from the FlyDSL case page.
- FP8 QK/PV MFMA with in-kernel q quant and small-Q overlap of q conversion with first KV loads (#6037). [I] our per-64 UE8M0 scales
  must be folded into P or K.
- Cheap A/B: BLOCK_K 32 when CTAs > CUs (aiter PR #5294, closed). Weak: its +43% was on an older 16-head base, not our code.

## Do NOT copy
- #87's "BLOCK_M 64 when rows fill a CU round": already in our incumbent (`_dsv4_block_m`), never fires at T <= 240.
- FlyDSL bf16 partials (ours fp32), its extra page 64 (ours 256 - change the shift constant), its exact-n_pages dispatch; its absolute
  times are no target (not below ours at >= 64 rows, half-full inputs).
- #6037's flat 512-wide e4m3 record with scalar scale, single segment, no sinks/rope trailer, 2112-id shapes.
- #7242's 528 B MXFP8 / 288 B NVFP4 records and GLM #312's 576 B rows: KV layout changes, out of scope.
- No standalone inverse RoPE exists to remove: production passes inv_rope into the reduce (stage file is the inv_rope=None variant);
  keep the INV_ROPE path of the reduce working if you touch it.

## Correctness rule for any new / fused reduce
- Retired splits write m=-inf, l=0 and leave part_acc unwritten (aiter #4919, in our image). Mask them
  (`mask=m_s > -inf, other=0`, sglang PR #46573); our current reduce (sparse_decode_reduce_hip.py:66) is unmasked.
