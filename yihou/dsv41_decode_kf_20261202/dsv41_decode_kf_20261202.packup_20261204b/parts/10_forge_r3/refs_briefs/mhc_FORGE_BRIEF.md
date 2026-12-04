# mHC round 3 steering: dsv41_mhc_boundary_decode (start = round-2 HEAD 9c51a1a, scored vs the ORIGINAL incumbent)
Paths relative to yihou/dsv41_decode_kf_20261202/. RUN = research/round3_refs/r2_forge_results/runs/dsv41_mhc_boundary_decode;
R2 = RUN/engine/forge_experiments; AN = R2/analysis/c921e6307ae58a51e57dc7b20faf5bfd25c92b89/generation-001/report.md (last full
analysis, iter-11); FIN = dsv41_decode_kf_20261202.packup_20261204/parts/4_forge_r2/results/remeasure_final; SHIM = forge/
ab_overlay5/_ov_mhc.py; SITE = forge/ab_overlay5q/sitecustomize.py; HB = RUN/engine/sglang/kernels/ops/layernorm/
mhc_boundary_hip.py. [D] = arithmetic on cited numbers; [INF] = inferred, not measured or read.

## 1. Goal and where the time is now
- Goal: >= 2x per bin vs the original incumbent, every case >= 1.0x, SNR gate 28.402 dB (RUN/ws/workset.yaml). Round-2 HEAD,
  sealed re-measure: S 1.7843x (min case 1.6401), M 1.7555x (min 1.6943), SNR 31.40-31.53 dB, noise floor 1.0985
  (FIN/FINAL.log, FIN/dsv41_mhc_boundary_decode_9c51a1a83b.json). Time left = 56.0% (S) / 57.0% (M) of original [D].
- e2e c320 AgentX, 6 overlays on D (k5q182 vs native k5a182, 12-04, lead): D step median -9.1% (running/rank 1-20), -11.1%
  (21-40), -0.4% (41-64); tok/s/GPU +2.5%, interactivity p50 +14.4%. Target bins = 1-20, 21-40.
- tool3 leave-one-out at B32 (step ms lost when the op is removed): mhc 0.73 > smla 0.71 > gemm 0.56 > indexer 0.22 >
  moe 0.19 > topk 0.12 (parts/5_overlay5_ab/results/r5_ab_loo.csv: X 31.475 ms, X-mhc 32.209 ms). mhc = largest lever.
- Remaining mhc time per decode step [D] = 74 hooked boundaries x cand_us + 6 unhooked x base_us: B8 (M48) 0.591+0.086 ms
  = 3.5% of the 19.61 ms X step; B32 (M192) 0.841+0.121 = 3.1% of 31.48 ms; B40 (M240) 0.990+0.136 = 3.2% of 35.32 ms
  (step ms: r5_ab_loo.csv; 74/80 hooked: forge/ab_overlay5/HITS_EXPECTED.md). Cross-check: 74 x (20.227-11.366 us) =
  0.656 ms vs LOO 0.73 ms. Each further 1 us/call = 0.074 ms/step [D].
- Per case, M = 6B (B8 = M48, B32 = M192, B40 = M240), cand us / speedup / us still to 2x [FIN json; last D]: M6 7.02/1.95/0.17;
  M12-48 7.48-7.99/1.79-1.86/0.51-0.84; M60-96 8.53-8.98/1.75-1.81/0.80-1.10; **M108 10.09/1.640/1.81; M120 10.21/1.645/1.81**;
  M132-192 10.47-11.37/1.73-1.78/1.17-1.45; **M240 13.38/1.694/2.04**. Weakest: M108, M120 (bin S), M240, M144 1.730 (bin M).
- Anatomy at iter-11 (AN 5.1, graph replay): two launch floors 3.46-3.51 us = 24-49% of the call; launch 1 (Gluon
  _hc_boundary_partial_kernel_gl*, routes gl4 M<=12 / K-split NW1 18-48 / NW2 60-96 / persist 108-192 / persist2 240)
  3.66-8.90 us; launch 2 (_k2_kernel: sinkhorn rows + norm/MXFP8 tiles) 3.04-4.83 us, sinkhorn-critical M<=30, norm-critical
  from M36. Step M96->M108 = +1.04 us (launch 1 +0.98): 32-row K-split CTA -> 36-row persist CTA (AN 6).
- CORRECTION to the round-2 brief: the hooked call is NOT stats-only. SHIM:67 declines when x or pre_prev is None; the
  hooked boundary applies hc_post, collapses with pre_prev, then stats (entry docstring, RUN/engine/mhc_decode.py:1-17).

## 2. What round 2 did (17 iters, 16 KEEP, 1 REVERT; forge mean-case 1.0 -> 1.1432 on top of round-1 best; R2/
candidates/index.jsonl, R2/forge_experience.md); no candidate failed SNR, compile or guard (RUN/logs/forge.log). KEPT
(mean-case step; us values from AN 1/5.3):
- it1 +1.0% XCD_REMAP norm-tile bijection (0.05-0.3 us, M12-240); it2 +0.3% NORM_FIRST order; it3 +0.2% YSQ_SCALAR at M>=192
- it4 +3.2% residual_out store hints (RO_CACHE, HB; still +0.09-1.21 us at M>=48, largest KEEP); it5 +1.7% in-lane slice
  reduce in _k2_sinkhorn_row (M6-30); it6 +2.0% launch-2 .wt norm/fp8 stores (+0.02-0.31 us) + launch-1 y hints
- it7 +0.4% / it12 +0.3% 32-float line partials PM_LINE 1/2 (+0.13-0.30 us; table ((12,0),(24,2),(42,0),(96,2),(108,0),
  (192,1),(240,1)), HB:2079); it12 added persist2 lines (M240)
- it8 +0.9% / it10 +0.6% balanced CTA row stride (persist M108-180, +0.55-0.66 us at M108; K-split NW1); it9 +0.5% tiled ysq
- it11 +1.1% Sinkhorn as one inline-asm DPP chain (VALU/wave 525 -> 440; -0.10..-0.36 us); it13 +0.2% K-split MINB/FMA;
  it15 +0.2% NORM_FIRST 16<M<=192 + XCD_AFFINE (M6 only); it16 +0.7% RA comb tile; it17 +0.3% ROW_XCD M in (108..192,240).
TRIED AND LOST (do not repeat without new evidence): it14 STRIP_FIRST at M60: correct, -0.05% -> REVERT (forge.log:229).
- D1 single launch with one-CTA last-arriver tail: loses 4.6 us at M12; best arrival (per-XCD tagged words) already 1.73 of
  the 2.66 us it removes; .cv loads 193 us (R2/scratch/G0_VERDICT.md). Distributed-tail form argued -0.45..+0.05 us, UNRUN.
- K-split balanced stride at NW2 (M72 +0.08, M84 +0.02 us); K-split NW2/NW4 at M108-192 (+0.27..+0.7 us); strides past one
  round (+1.8..2.7 us); lines at M30-42, M108 (neutral); slice-major lines at M108-180 (R2/lessons/iter_010.md, AN 6-7).
- Norm tiles 32x128, 32x64, 8x128, 8x256, 16x256, 8x512 lose to 16x128 (M>16) / 16x64 (M<=16) by 0-0.7 us; unmasked 64+16 strip
  split -0.1..-0.3 us; ysq proof-hiding loses 0.03 us at M96 / 0.1-0.3 us at M72-132 (mhc_decode.py entry/_k2_flags comments).
- XCD_AFFINE beyond M6 (premise falsified it15/16); y store hints at M18-192 (+-0.04 us); launch-2 OUT_CACHE .cs/unhinted
  (.wt wins at every M); residual_out hint strings other than the table (AN 7).
- Result not recorded: it17 lanes 2 (sinkhorn I-fetch / looped chain) and 3 (gl4 store policy); round-2 brief's
  flydsl_mega_mhc measurement left no trace in R2 (grep "mega": no hit).

## 3. Next directions, ranked by expected step-ms in bins 1-40 (us/call x 74 calls/step)
1. M240 (B33-40 bucket, weakest M case 1.694x, 2.04 us to 2x). (a) Q1: drop BOTH launch-1 y hints at M240 - measured -0.19 us,
   4/4 rounds (AN 7 Q1); NOT applied: _HC_BOUNDARY_Y_CACHE still has (240,".cs") and Y_PCACHE (240,".cs")
   (HB:1972-1973); re-time, persist2 lines (it12) changed the write mix. (b) D4: persist2 as 240 CTAs,
   3 per slice, one 64-row block + one 16-row tail reusing hc_fn in LDS: 0.5-1.0 us, untried (AN 7). Ceiling ~0.09 ms/step [D].
2. M108/M120 (weakest S cases 1.640/1.645x, 1.81 us to 2x; step M96->M108 +1.04 us). D8: NW4 K-split (8 waves) with the
   balanced 36-48-row stride = 240 CTAs with K split across wave groups, 0.2-0.5 us, untried; check VGPR/LDS fit first
   (K-split: 32 KB LDS, 92 VGPR at 4 waves; AN 7).
3. Distributed-tail fusion (D1 form 2): the only route that removes a 1.7 us launch floor (= 0.13 ms/step [D]); bound argued
   <= ~0.5 us at M6-12 (G0_VERDICT.md "Round 10"); spec = run g1d.py D-arm; adopt only if A-D >= 0.5 us in every group.
   Read section 4 first: a one-launch boundary+norm needs a shim rewrite.
4. B8 row-XCD gap: M48 not in _K2_ROW_XCD, so B8 runs no ROW_XCD launch (HITS_EXPECTED.md: mhc_norm_rowxcd 0 at B8, 444 at
   B32/B40), though M48 passes the entry gate (M>8, NORM_FIRST on, nt 120 %8==0) [D]; why it17 stopped at 108 is not recorded.
   Screen ROW_XCD at M12-96 with it17's protocol (>=4 interleaved runs/arm + fresh confirmation batch); <= 0.1 us [INF].
5. M192 launch 1: 64-row persist stride with row-major lines cost +0.24 us on launch 1 (EA writes +3.8%, write stalls
   35k->41k; AN 6). Try balancing M192 too (_HC_BOUNDARY_GL_PERSIST_BALANCE = (96,192,4), HB:2116) or slice-major lines there.
6. Small-M coupling penalty (full-L1-L2) +0.21..+0.48 us at M6-30 (AN 6); gl4 (M<=12) has no residual_out policy: add a defaulted
   trailing constexpr (it4 pattern), not a local kernel copy (R2/orchestration/iter_017/critic_review.md lane 3).
7. External, post+pre form (our call has both, see section 1 correction): aiter #8840 small_m HIP mega_mhc post+pre at 9..128
   rows 7.38-8.85 us (MI355X graph; research/round2_refs/mhc_refs.md row 2) vs our M108/120 10.09/10.21 us. NOT in our aiter
   pin 581579ab (mhc_review.md Ref 2); different harness [INF]. Price it only for the M96-144 dispatch, keep our outputs.

## 4. INTEGRATION CONTRACT (every KEEP must satisfy it, else it cannot ship in the overlay)
- The shim does NOT call entry(). It imports the checkout entry and re-implements its two launches (SHIM:45-132):
  - from mhc_decode.py (E): _NUM_SLICES, _NORM_BM, _NORM_BH, _K2_WARPS, _K2_XCD_OFF, _K2_ROW_XCD, _k2_xcd_affine(M),
    _k2_norm_first(M), _k2_flags(M, ysq_layout) -> dict, _k2_out_cache(M), and _k2_kernel launched as
    _k2_kernel[(M + nt,)](y, w, ysq, xq, norm, xs, part_mix, part_sq, hc_scale, hc_base, pre, post, comb, M, H, 1/H, eps,
    1/k, rms_eps, grid_m, MIX, HC, NUM_SLICES, SLICES_PAD, SLICES_A, SLICES_B, ITERS, EPS, REP, BM, BH, XCD_REMAP,
    NORM_FIRST, XCD_AFFINE, XCD_OFF, ROW_XCD, YSQ_M1, YSQ_SCALAR, YSQ_TILED, OUT_CACHE, PM_LINE, num_warps) (SHIM:116).
  - from mhc_boundary_hip.py (hb): _hc_boundary_partials(x, residual, post, comb, pre_prev, hc_fn, res_out, y, *, hc_mult,
    ysq, pm_line=True, ysq_tiled=True) -> (part_mix, part_sq, ysq_layout) with pm_line decoded from shapes alone (SHIM:77-81);
    _hc_slice_blocks, _hc_sinkhorn_rep, HcCoefficients, Mxfp8Activation, hc_boundary_fused_deferred(x, residual, post_in,
    comb_in, pre_prev, hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, rms_eps, hc_eps), rmsnorm_with_sinkhorn(x, weight,
    eps, coefficients, *, emit_fp8, fake_quant). Keep all names, signatures, return tuples and layouts.
- Keep mhc_decode.py, entry(x, residual, post, comb, pre_prev, hc_fn, hc_scale, hc_base, norm_weight) -> 8 outputs, and the
  module-level _install_checkout_modules((rmsnorm_fake_quant_amd_gfx95, mhc_boundary_hip)) call (RUN/engine/mhc_decode.py:47-50).
- New _k2_kernel constexprs: trailing, with a default equal to today's behaviour; compute any new per-M launch knob in a
  module-level function or table (like _K2_ROW_XCD) so the shim can feature-detect it (SHIM:30-43); say so in the commit.
- New per-launch helper or a third launch: the shim must be updated by the leader; a one-launch boundary+norm cannot sit in
  hc_boundary_fused_deferred as is (norm weight/eps arrive only in rmsnorm_with_sinkhorn) [INF from SHIM:65-108].
- Editable modules: only sglang.kernels.ops.layernorm.{mhc_boundary_hip, rmsnorm_fake_quant_amd_gfx95} + the entry
  (RUN/engine/EDITABLE_SOURCES.json; SITE:67-68). mhc_boundary_hip.py IS editable (round-2 late iters listed only mhc_decode.py,
  critic iter_017). Any new module must go into EDITABLE_SOURCES.json and the install list, and must not overlap other ops'
  modules (SITE enforces disjointness and raises): indexer aiter.ops.flydsl.kernels.mqa_logits.*, sglang.kernels.ops.
  attention.dsv4.{fp4_indexer_hip, candidate_blocks_hip}; smla aiter.ops.triton._gluon_kernels.gfx950.attention.sparse_mla,
  aiter.ops.triton.attention.pa_decode_sparse, sglang.kernels.ops.attention.sparse_decode_reduce_hip; gemm aiter.ops.triton.
  _triton_kernels.gemm.basic.gemm_afp8wfp8, aiter.ops.triton.gemm.basic.gemm_afp8wfp8; moe aiter.ops.flydsl.kernels.
  {mixed_moe_gemm_2stage_common, mixed_moe_gemm_2stage, mxfp4_gemm2}, aiter.fused_moe. Do not import those from mhc code.
- No build steps or extern libs outside the checkout (Triton/Gluon JIT + inline asm, as now).

## 5. Do not regress
- Hooked range: SHIM:67 takes 1 <= M <= 256 with x/pre_prev present, hc_mult 4, sinkhorn 20, hc_eps 1e-6; everything else
  (6/80 verify boundaries: layers 0, 1, 14, 37-39; all draft-stage mHC at 5B rows via combine/mix_stats/hc_post; final
  mhc_combine; prefill M > 256) runs the original (HITS_EXPECTED.md). Keep that original path byte-identical; do not
  change hc_boundary_fused_deferred/rmsnorm_with_sinkhorn behaviour for inputs the shim declines.
- Workset Ms are the 21 graph buckets (B 1-8, 10..20, 22..32, 40; RUN/ws/workset.yaml). Per-M tables must keep a safe
  default for any other M in 1..256 (eager / non-bucket calls still reach the commit kernels through the shim) [INF].
- Every case >= 1.0x vs original; no case slower than its round-2 HEAD time beyond noise (FIN json cand_us).
