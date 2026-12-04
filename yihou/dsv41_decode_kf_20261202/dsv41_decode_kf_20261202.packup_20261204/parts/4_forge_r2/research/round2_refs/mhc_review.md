# Adversarial review of mhc_refs.md (2026-12-03)

Method: gh api / gh pr view on every PR, compare of each merge commit against our aiter pin 581579ab5
(`repos/ROCm/aiter/compare/581579ab5...<sha>`), code reads of the saved sources (src_mhc/, aiter main clone
826369e9ab, forge/img_src/aiter, aklr_clone 7ce3f94, sgl5d5), and the AKLR schema JSONs' per-workload
`microseconds`/`speedup`. No GPU run. [I] = inference.

## Header (incumbent numbers)
- CONFIRMED: measure/ws_baseline/kernel_per_call.csv gives partial+sinkhorn 10.19+7.58 (T6), 11.12+7.81 (T60),
  12.55+7.80 (T120), 13.43+8.72 (T180), 16.27+8.96 (T240), 80 calls/step; fake-quant 3.45-4.03 us x 40/step.
- CONFIRMED: op_mhc.py docstring (forge/build/ops/op_mhc.py:3-7) shows the captured stats-only call
  `hc_boundary_fused_deferred(None, residual, None, None, None, hc_fn, ...)` + `rmsnorm_with_sinkhorn(..., emit_fp8=True)`.
- DOUBTFUL: `_rmsnorm_fake_quant_fp8` is booked under op_row `attn.<rest>` (kernel_per_call.csv), and
  decode_op_shapes.md:47 lists a q_norm fake-quant at [T,1280]; op_mhc.py names only 2 kernels per boundary (norm+MXFP8
  ride in `_rmsnorm_sinkhorn_kernel`). So Ref 1's "replaces partial + sinkhorn + fake-quant" is not supported for the
  fake-quant kernel [I: it is likely the attention q_norm, not part of the boundary]. HOT_OPS.md:81 lumps it in too.

## Ref 1 - sglang #51267 -> aiter flydsl_mega_mhc: CONFIRMED (one open point narrowed)
- PR OPEN, kkHuang-amd, head e8abb55e452d; saved diff: `can_use_mega_mhc` diff:56, `_mega_mhc` diff:81, call sites in
  deepseek_v4_platform_stage.py `forward_hc_pre_from_prev_fused_boundary`. Body: DEP2, 2x MI355X, 64 rows/rank,
  2.49 -> 1.29 ms/step (1.93x), GSM8K 0.898, e8m0 bit-equal, 3e-5 rel - quoted correctly. CI Base/Extra currently red.
- aiter #6179 MERGED 31aef274b1; ancestor of our pin (compare: pin 656 ahead, 0 behind). forge/img_src
  `mega_mhc_kernels.py:337` = `def flydsl_mega_mhc`; kernels/mega_mhc.py 1706 lines - confirmed.
- Open point narrowed by code read: SGLang `hc_boundary` with pre_prev=None uses copy 0
  (sgl5d5 deepseek_common/amd/deepseek_v4_fused_mhc.py:506-509 `y = new_residual[:, 0, :]`), and FlyDSL mega_mhc with
  pre_mix=None sets IDENTITY_PRE and normalizes stream 0 (img_src mega_mhc_kernels.py:443, kernels/mega_mhc.py:952-953).
  So the stats-only + norm(copy 0) semantics match at the boundary call. Still NOT checked: whether the TP4 AR fusions
  (`attention_mhc_fusion` / `moe_mhc_fusion`, fused_mhc.py:544-567) accept the PR's `HcMixes` stand-in in place of
  `HcCoefficients` (AKLR #88 body line 17 says its own stand-in makes those fusions fall back). Must be tested in tool3.

## Ref 2 - aiter HIP mega_mhc (+small_m, post192/mid768): CONFIRMED paths/numbers, applicability OVERSTATED
- main 826369e9ab: `mega_mhc` at aiter/ops/mega_mhc.py:612, docstring pre_mix=None at :638-639, variant table :119-145,
  small_m switch :879-886; csrc/kernels/mega_mhc.cu:2793 `mega_mhc_kernel`, :3205 `mega_mhc_small_m_kernel` - confirmed.
- PRs: #8840 MERGED ca48ac131a (yhl-amd); #8694 MERGED 930e954bc1 (478 ahead of pin, NOT in pin - confirmed); #6520
  MERGED 109c9e2de4, in pin (351 behind). Omission: #8840 is ALSO NOT in our pin (589 ahead).
- #8840 numbers quoted correctly (MI355X, CUDA graph, median of 9 alternating rounds: post 9..64 rows 8.48-9.05 ->
  7.38-7.93 us; 72/96 7.91-8.14; 127/128 8.41-8.85; DEP8 AgentX c128 P90 interactivity +2.13% with router). Missing
  caveat: the +2.13% e2e used the pre-port plugin_poc kernels on an older tree and was not re-measured (body line 54).
- WRONG applicability: small_m is selected only when the call has post-mix AND pre-mix (mega_mhc.py:879-883; #8840 body
  line 20). Our stats-only call has neither, so it would not take small_m. post192 shares mid256's kernel for no-post
  calls (mega_mhc.py:122-123 comment), so its gain does not apply either. The [I] "7.9-8.9 us vs our 20.4 us at T120"
  compares a post+pre call with our no-post call.
- Ref 3 data point (KF baseline mega_mhc 12.6/13.5/14.6/14.9 us) is at r4fin SUMMARY.md:15 (not :14); values correct.
  "aiter 0.1.29" appears in dsv41_kf_20261120 workset environment.yaml / HANDOFF.md (not re-opened).

## Ref 3 - our round-4 KF mhc_seam_mxfp8_decode-1d58a52: CONFIRMED
- File exists, 1676 lines, SPDX MIT. SUMMARY.md:10 kernel-only 1.20/1.23/1.29/1.24x, :15 ms base/cand, :19-27 run()
  edits - quoted correctly. Our M bin T126-240 is correct (B21-40 x 6). Semantics are vLLM post+pre (with post).

## Ref 4 - aiter #8373 FlyDSL mhc_post_pre_rmsnorm / vLLM #69017: CONFIRMED with one attribution fix
- #8373 CLOSED (not merged), Fangzhou-Ai, head dfd571296b; files mhc_post_pre_rmsnorm.py / mhc_post_collapse_rmsnorm.py
  exist at that head. They are NOT on aiter main (main has only mega_mhc.py, mhc_res_layout.py, mhc_seam.py [gfx942
  two-launch seam #6403]) - so a port must take them from the PR head.
- vLLM #69017 OPEN, Fangzhou-Ai, head 87d7d83147. Numbers 9.86/12.85/13.20/13.69 -> 9.90/11.30/11.40/11.77 us and MXFP8
  160-256 1.14-1.15x are from the #69017 body (call-site bench, CUDA graph 20 calls x 4 input sets, best of 5) - correct.
  Baseline = vLLM main HIP Mega-MHC seam (with post), not our triton chain. "slower from 288 rows" is in #8373 body - correct.
- Split table, XCD b%8 rule, 0 scratch / max 234 VGPR: #8373 body lines 55-56 - correct. Applicability point in favour:
  #8373 body line 53 lists "without post-mix" and "identity pre gate" variants, i.e. our stats-only form is supported.
  #8373 bench used FlyDSL 0.5.0 / aiter 9569fb31a; FlyDSL version in our image not checked.

## Ref 5 - AKLR #88 GEAK Triton boundary+norm: CONFIRMED, one range WRONG
- PR OPEN, zhaoan12-prc, head b3b55c3369. Saved MXFP8 schema JSON is byte-identical to the PR-head file; extracted
  aklr88_mxfp8_boundary.py equals the schemas' `boundary.py` source. Line refs (grid :4-13, consts :32-34, barrier :59-74,
  pre_prev load :223, launch :348) - confirmed.
- Body numbers correct: 184/314 1.02-1.48x, 199/292 1.02-1.30x, 27/27 1.83-2.34x, set +9.52% P90 c32, sglang 0.5.23,
  aiter 285579b, c32 TP2 / c64 TP2+DP2.
- WRONG: "T 1-384 measured" - the boundary_norm schemas' workloads span n_tokens 1-8171 (184 and 199 points);
  only hc_pre_norm spans 5-320.
- Applicability caveat confirmed: no pre_prev=None path (load at :223), and body line 17 says the route falls back on
  the TP4 all-reduce fusions - so it does not cover our TP4 stats-only call as is.

## Ref 6 - AKLR merged deepseek_v4_hc_boundary(_post): CONFIRMED
- #429 MERGED 36b0ef2, ancestor of 7ce3f94; four dirs n_slices80/160 present; author "Cursor agent (DSv4.1 TP2 tuning)".
- Per-workload JSON values match: post n80 T30-240 7.09-13.1 us, 1.12-1.29x; stats n80 T96-240 7.93-10.9 us,
  1.09-1.17x; n160 T1-24 5.94-6.82 us (post 1.33-1.50x, stats 1.10-1.14x).
- Added caveats: the stats-only schema has no points between T24 and T96 (our T30-90 uncovered); its T6 6.36 us at 1.12x
  implies a ~7.1 us baseline vs our 10.19 us `_hc_boundary_partial_kernel` at T6 [I: different harness/cache state].

## Ref 7 - aiter #7181 Gram post+pre: CONFIRMED
- MERGED 9f3cba25ee (iraj465), NOT in our pin (325 ahead) - not stated in refs. mhc_post_pre_gram.cu:67 `produce`, :329
  `finish`; tuned tables only for hidden 7168/4096 (:642-646, :680-681). MI355X vs post-#6030 main, hidden 7168:
  1.16-1.42x replayed / 1.04-1.30x rotating, route 1-1023 rows (body line 12, 18) - correct.

## Ref 8 - AKLR aiter-provider mhc_fused_post_pre / mhc_pre: MOSTLY CONFIRMED
- Dirs exist (flydsl: 4096/7168 fused_post_pre, mhc_pre 7168; hip: 7168). schemas_all.txt:341-345: fused_post_pre
  7168 hip 1.24-1.26x, flydsl 1.26-1.52x; 4096 flydsl 1.15-1.50x - correct. mhc_pre 7168 is "unmeasured" (:344), so
  the speedup must not be attributed to mhc_pre. aklr_report.md:29 aiter.plugin absent - confirmed.

## Not ported (CUDA only): not checked.
