# gemm (dsv41_mxfp8_gemm_decode) round 3 brief: start at 950c607, scored vs the ORIGINAL incumbent (sealed workset, 45 dB)
Shapes N x K: wo_b 5120x8192, gate_up 4608x5120, wq_b 32768x1280, down 5120x2304, wqkv_a 1792x5120; M = 6B verify rows,
B in {1..8,10,..,32,40} (21 buckets). Bin S = M6-120 (running/rank 1-20), bin M = M132-240 (21-40). [INF] = inference.
Path keys: R2 = research/round3_refs/r2_forge_results/runs/dsv41_mxfp8_gemm_decode/engine/forge_experiments;
AN = R2/analysis/c178189c1683e89e68ad252a34e642a9d88e8134/generation-001; FIN = dsv41_decode_kf_20261202.packup_20261204/
parts/4_forge_r2/results/remeasure_final; OV = forge/ab_overlay5; OVQ = forge/ab_overlay5q (all under yihou/dsv41_decode_kf_20261202/).

## 1. Goal and where the time is now
- Round-2 result vs original (FIN/FINAL.log, FIN/dsv41_mxfp8_gemm_decode_950c607faf.json): S 1.1451x (min case 1.0005),
  M 1.1656x (min 0.9968), SNR >= 55.47 dB, noise 1.338. Goal stays >= 2x per bin, every case >= 1.0x.
- Lead (first-hand): e2e c320 all overlays on D (k5q182 vs k5a182, 12-04) D step median -9.1% at running/rank 1-20,
  -11.1% at 21-40, -0.4% at 41-64. tool3 leave-one-out at B32 (step ms): mhc 0.73, smla 0.71,
  gemm 0.56, indexer 0.22, moe 0.19, topk 0.12. Per-op delta x 40 layers at M192 = (74.1-69.2) us x 40 = 0.20 ms per
  verify forward (FIN sums) -- the gap to 0.56 ms is not explained here [open].
- Per-case us, original -> 950c607 (FIN json); B-floor = measured cold read-B-once stream incl. launch (AN/global_profile/
  sweep_table.md, at c178189):

| shape | M48 (B8) | M96 (B16) | M144 (B24) | M192 (B32) | M240 (B40) | B-floor | M192 cand/floor | share of sum @M192 |
|---|---|---|---|---|---|---|---|---|
| wo_b | 13.7->13.4 | 18.4->15.6 | 23.8->18.4 | 21.6->21.6 | 31.3->24.3 | 7.2-8.5 | 2.90 | 31% |
| gate_up | 10.3->9.1 | 13.3->12.0 | 16.1->12.8 | 15.2->15.3 | 20.4->19.2 | 5.5-6.1 | 2.52 | 22% |
| wq_b | 10.2->9.6 | 13.6->11.3 | 16.5->13.4 | 17.4->14.9 | 20.5->17.1 | 7.2-7.3 | 2.05 | 22% |
| wqkv_a | 6.8->5.5 | 7.5->7.2 | 9.9->8.3 | 10.4->9.5 | 10.8->10.0 | 3.4-3.9 | 2.76 | 14% |
| down | 6.5->5.5 | 9.0->6.4 | 9.1->6.9 | 9.5->7.9 | 11.2->10.1 | 3.9-4.0 | 2.02 | 11% |
| sum | 47.5->43.0 | 61.8->52.4 | 75.4->59.8 | 74.1->69.2 | 94.2->80.7 | | | |

- Un-improved cases (FIN json, speedup <= 1.05): wo_b M180 0.9968, M192 0.9992, M168 1.020, M6-M60 1.01-1.03;
  gate_up M180 0.9973, M192 0.9984, M120 1.0005, M18 1.04, M60 1.05; wq_b M36-M60 1.03-1.07; wqkv_a M84/M96 1.04/1.05.
  wo_b M180/M192 and gate_up M120/M180/M192/M240 still run plain_json (AN/global_profile/sweep_table.md "path").
- 2x ceiling [INF, arithmetic on FIN base_us and AN B-floor]: in bin S the big-weight shapes cannot reach 2x vs original
  even at the floor (wo_b M48 needs 6.84 us < floor 7.18; gate_up M48 5.15 < 5.48; wq_b M48 5.1 < 7.22). Bin M has room:
  original/floor at M192 = wo_b 2.9, gate_up 2.5, wq_b 2.4, down 2.4, wqkv_a 3.0. Spend round 3 on M >= 132 first.

## 2. Round 2: kept / failed (R2/experience.jsonl, R2/forge_experience.md, R2/lessons/*.md; mean = 105-case mean vs r2 start)
Kept (13 commits, 1.0000 -> 1.0924; patches forge/final_r2_20261203/forge_status_consolidated/final_r2_20261203/patches/
dsv41_mxfp8_gemm_decode/0002-0015, headers carry no description):
- it2 +0.67%: split-K counters spaced one per 128 B line (CNT_STRIDE 32); matters only on split-5 rows (+6-8%, AN F4).
- it4 +0.40%: AS_PAIR, activation scales of 2 K steps per 8-byte load (+2..+20% when off, grows with K steps; AN F3).
- it5/it7/it10/it12/it16/it17/it20 (+0.4..+2.1% each): dispatch-table moves of plain cases onto Gluon ring rows
  (it7: gate_up/wo_b M132-168 ring 64x64 NBUF6 BSU+ASP, e.g. gate_up_M132 14.64->11.83, wo_b_M144 20.91->18.71 us).
- it6 +0.61%: BS_UNIFORM (weight scales as wave-uniform s_load) with a 4-byte-alignment guard; worth 0-4% (AN F3).
- it13 +0.20%: SPLITS option in the ring kernel (same-XCD last-arriver fold); only wo_b M6/M12 rows landed (9.64/9.91 vs
  10.09/10.33 us); B_CG=1 landed on wqkv_a M6-30, down M72-96/M168-192.
- it15 +0.38%: BN16 panels share a 32-row weight-scale row; it19 +0.18%: per-step scale loads (_ring_scales).
- it18 +0.27%: plain 128-row M-block, K split 3, weight copies .cs for wo_b/gate_up M72-120, wo_b M240.
Failed (REVERT unless stated):
- it1 0.9987x: ragged ring + split-K + fixed-order fold (wo_b M72-240, gate_up M132-240).
- it7 phase 2 (lessons/iter_007.md): last-arriver fold in the ragged kernel, gate_up_M144 S3 23.3 us vs 14.6 incumbent;
  the same split storing partials WITHOUT the hand-off ran 13.77 us, and the S3 split itself in a harness 11.7-12.0 us
  -> the fold/hand-off, not the split, costs ~10 us. BM_T=32 NBUF6 needs 172,032 B LDS > 163,840 B.
- it8 (lessons/iter_008.md): split-1 rings on wo_b M48/M96/M120 0.63-0.90x, ragged ring on wo_b/gate_up M96-192
  0.48-0.78x; plain tile variants 0.70-1.00x; (64,128,512,3,4,2) OutOfResources.
- it13: ring split-K on wo_b M48 (14.5-23.3 vs 13.27 us), M108 (20.96 vs 17.62), gate_up M6/M12 S2/S4 (7.4-9.0 vs 6.7/7.4);
  B_CG=1 loses 0.66-0.94x on multi-block rows (down M18-60, gate_up M24-60/M132-168/M240, wo_b M132-168).
- it9 FOLD_PACK24, it14 FOLD_ABLATE, it3/it11/it21/it22 table moves: +0.09..-0.09% (below the keep bar). AN F5: NBUF over
  the 2-WG/CU LDS budget loses (down_M36 NBUF18 +41%; gate_up_M240 NBUF6 +15.8% vs NBUF5 -5.7%).
Agent's open directions at c178189 (AN/report.md "Prioritized"): P2 ring + K split over a deterministic fold (wo_b,
gate_up M72-120, wqkv_a large); P3 remove the scale prologue (BN16 wqkv_a B scales still 40 per-lane ubyte loads);
P4 stop re-streaming B on 3-4 M-block shapes; P5 wq_b ragged T0 4.6 us (31%).
## 3. Ranked round-3 directions
1. wo_b + gate_up M132-240 (53% of the M192 sum; all 4 sub-1.0x cases): one launch that reads B once per N panel.
   Evidence: B re-streamed 3-4x on 64-row M-blocks, L2 traffic / unique B = 6x (AN F7); wo_b_M144 stream part 14.9 ->
   18.3 us when moved to 3 M-blocks (AN F2); cand/floor 2.5-2.9 at M192 (table). Build an all-rows WG (ragged main+tail
   sharing each B fragment, as the wq_b ragged kernel) with a K split of 2-3 over >= 216-240 WGs, and replace the
   last-arriver hand-off: it is the measured ~10 us blocker (it7). Candidate designs: ordered fp32 slabs [KS,M,N] summed
   in order (aiter #8607 decode split-K, research/round2_refs/gemm_refs.md #3) or a fold whose arrival needs no spin
   (AKLR gemm/small_m.md section 4, "no split that waits on another"). Price the fold first on gate_up_M144 / wo_b_M192.
2. wq_b M72-240 ragged T0 4.6 us = 31% (AN F2/P5) and wq_b M36-60 at 1.03-1.07x: first tile copies before scale loads,
   overlap the EPI=1 LDS-exchange epilogue. wq_b timings carry 2-9% rsd: A-B-A-B >= 4 runs per arm (AN Limitations).
3. wqkv_a / down M132-240 (cand/floor 2.0-2.8): same B-once kernel as 1 if it generalises; wqkv_a BN16 weight scales
   wave-uniform (AS_PAIR analogue was worth 11%, AN P3). down_M132 still lacks AS_PAIR [check at 950c607].
4. Bin S big-weight shapes are floor-capped (section 1): only T0 work pays (plain split T0 4.4-5.7 us vs ring 1.2-2.6 us,
   AN F2); wo_b M6-M60 split-1 rings lost 18-40% (64 serial K steps, AN F6). Do not spend > 15% of the session here.
Do not: weight (16,16) preshuffle or any load-time weight transform (R2/program.md:48 contract); NBUF beyond the
2-WG/CU LDS budget; BS_UNIFORM on down 64-wide rows (+2.1%); MFMA scheduling (analytic MFMA floor <= 22% of time, AN F7).

## 4. INTEGRATION CONTRACT (the D-engine shim must load round 3 unchanged)
- Entry file `gemm_decode.py` at the run root, function `entry(xq, xs, w, ws) -> bf16 [M, N]` (xq fp8 e4m3 [M,K] contiguous,
  xs ue8m0 [M,K/32], w fp8 e4m3 [N,K] row-major NOT preshuffled, ws ue8m0 [ceil(N/32),K/32]); no M bound of its own.
  The shim calls exactly `E.entry(xq, xs, weight, weight_scale_ue8m0)` after `(xq, xs) = m.mxfp8_operand(input_2d,
  input_scale)` and reshapes the output (OV/_ov_gemm.py:55-75 patch()). R2/program.md:46-49 also binds: deterministic
  output (no atomics in arrival order), no host sync, no state across calls, graph-capture safe.
- Keep the module-level names the shim's classify() reads: `_ragged_cfg(M, N, K)`, `_ring_cfg(M, N, K)` and the dict
  `_ROWS[(N, K)][M]` (OV/_ov_gemm.py:40-48). Renaming any of them breaks KFOV_GEMM_DETAIL=1 runs.
- Keep `_install_checkout_modules(names)` (OV/src/dsv41_mxfp8_gemm_decode/gemm_decode.py:26-50): it refuses if an
  editable module was imported first, inserts a `_CheckoutModules` meta-path finder answering only for `names`, and
  asserts each resolves under the checkout. The shim's isolation probe keys on that class name (OVQ/sitecustomize.py:198-209).
- Editable modules today: aiter.ops.triton._triton_kernels.gemm.basic.gemm_afp8wfp8 and
  aiter.ops.triton.gemm.basic.gemm_afp8wfp8 (OVQ/sitecustomize.py:75; EDITABLE_SOURCES.json in OV/src/...). A NEW module
  is allowed only if listed in both `_install_checkout_modules(...)` and EDITABLE_SOURCES.json; tell the lead, because
  OVQ EDITABLE["gemm"] is hard-coded and any other module loaded from the checkout raises (OVQ/sitecustomize.py:176-181).
- Disjoint from the other ops' editable prefixes (OVQ/sitecustomize.py:67-78): mhc sglang.kernels.ops.layernorm.{rmsnorm_
  fake_quant_amd_gfx95, mhc_boundary_hip}; indexer aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4{,_rowgroup},
  sglang.kernels.ops.attention.dsv4.{fp4_indexer_hip, candidate_blocks_hip}; smla aiter.ops.triton._gluon_kernels.gfx950.
  attention.sparse_mla, aiter.ops.triton.attention.pa_decode_sparse, sglang.kernels.ops.attention.sparse_decode_reduce_hip;
  moe aiter.ops.flydsl.kernels.{mixed_moe_gemm_2stage_common, mixed_moe_gemm_2stage, mxfp4_gemm2}, aiter.fused_moe.
  Do not import or edit any of these from the gemm checkout.
- Triton/Gluon JIT only: no build step or file outside the checkout; COMMIT names the HEAD (OVQ/sitecustomize.py:134-146).

## 5. Do not regress
- M > 256 / bias / preshuffled W: shim calls the image's original (OV/_ov_gemm.py:51-52); entry() stays correct for any M.
- Everything not in the 105-case workset reaches entry() and falls to the json branch (checkout plain kernel + aiter's
  GEMM-AFP8WFP8_A32_W32X32 tile; OV/_ov_gemm.py:20-23): draft stages (5B rows; wq_a, wkv, wq_b, wo_b, gate_up, down),
  indexer wq_b, Engram wkv, the 2 eager DSpark GEMMs per step (HITS_EXPECTED.md gemm row; per-shape split UNVERIFIED).
  Keep that branch the original path: edits to the plain kernel must leave json-tile behaviour and speed unchanged; add
  table rows only for the 6B M grid. [INF] Rows key on (N, K, M) only: a draft call with M = 5B in {30,60,120,180} on a
  workset (N, K) takes the tuned row (draft N, K unverified; check with KFOV_GEMM_DETAIL=1).
- Every case >= 1.0x vs original, SNR >= 45 dB, graph replay == eager, bitwise-repeatable output.
- Not this op (leave alone): wo_a, compressor bf16, index wk tiny_gemm, weights_proj GEMV, router GEMM, lm_head (OV/HITS_EXPECTED.md).

