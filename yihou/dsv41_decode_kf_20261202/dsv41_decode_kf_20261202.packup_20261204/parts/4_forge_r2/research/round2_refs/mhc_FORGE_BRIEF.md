# mHC round 2 steering (boundary stats-only call: hc_mult 4, hidden 5120, Sinkhorn 20, TP4 + DPA4, T = 6B, gfx950)
Round 1 independent re-measure (best, 12:08Z): 1.41x (bin S) / 1.46x (bin M). Goal >= 2x; every case >= 1.0x. Sources: research/round2_refs/mhc_refs.md + mhc_review.md.
Scope = our captured call only: `hc_boundary_fused_deferred(None, residual, None, None, None, hc_fn, ...)` + `rmsnorm_with_sinkhorn(..., emit_fp8=True)`
(op_mhc.py:3-7), i.e. `_hc_boundary_partial_kernel` + `_rmsnorm_sinkhorn_kernel`. Post + collapse stay in the TP4 AR fusions
(`all_reduce_mhc_post`, `moe_finalize_all_reduce_mhc_post`): collectives are parked until Forge stops (user 2026-12-03).
`_rmsnorm_fake_quant_fp8` is NOT part of this op (review: booked under attn.<rest>, likely the q_norm) - do not fold it in.

## Incumbent and per-bin targets (tool2 graph replay, measure/ws_baseline/kernel_per_call.csv, partial + sinkhorn, us)
| T | 6 | 60 | 120 | 180 | 240 |
|---|---|---|---|---|---|
| incumbent | 17.8 | 18.9 | 20.4 | 22.2 | 25.2 |
| 2x target | <= 8.9 | <= 9.5 | <= 10.2 | <= 11.1 | <= 12.6 |
Bin S = T 6-120 (B 1-20), bin M = T 126-240 (B 21-40). [I] 2x needs the two launches merged into one: tuning the partial
kernel alone gave 1.09-1.50x in merged AKLR #429 (deepseek_v4_hc_boundary n_slices80/160, 5.9-13.1 us, TP2 harness).

## Read first (aiter MIT, sglang/vLLM Apache-2.0, AKLR MIT/Apache)
1. aiter FlyDSL `flydsl_mega_mhc` - already in OUR aiter pin 581579ab (aiter #6179, merge 31aef274b1); routed for this exact
   model by sglang PR #51267 (OPEN, head e8abb55e45): DEP2, 64 rows/rank, mHC seams 2.49 -> 1.29 ms/step (1.93x),
   e8m0 bit-equal, other outputs <= 3e-5 rel (PR body).
   git clone --filter=blob:none https://github.com/ROCm/aiter && cd aiter && git checkout 581579ab
   - aiter/ops/flydsl/mega_mhc_kernels.py:337 `flydsl_mega_mhc`, :443 pre_mix=None -> IDENTITY_PRE (normalizes stream 0);
     aiter/ops/flydsl/kernels/mega_mhc.py (1706 lines), :952-953.
   - Semantics match our stats-only call (sglang pre_prev=None uses copy 0: sgl5d5 deepseek_common/amd/deepseek_v4_fused_mhc.py:506-509).
   - sglang route: git clone --filter=blob:none https://github.com/sgl-project/sglang && cd sglang && git fetch origin pull/51267/head
     && git checkout e8abb55e45; read deepseek_v4_fused_mhc.py (`can_use_mega_mhc`, `_mega_mhc`) and deepseek_v4_platform_stage.py.
     Local copy: research/round2_refs/src_mhc/sglang51267_e8abb55e45.diff (:56-117).
   -> First action: measure flydsl_mega_mhc (no post, pre_mix=None, MXFP8 out) at T 6/60/120/180/240 in the campaign harness
      and take it as the round-2 starting point if it beats round 1. NOT verified: whether the TP4 AR fusions accept the PR's
      `HcMixes` in place of `HcCoefficients` - the leader checks this e2e in tool3; Forge keeps the op's output contract.
2. aiter FlyDSL `mhc_post_pre_rmsnorm` (PR #8373, CLOSED, NOT on aiter main - take from the PR head):
   cd aiter && git fetch origin pull/8373/head && git checkout dfd571296b
   - aiter/ops/flydsl/kernels/mhc_post_pre_rmsnorm.py, mhc_post_collapse_rmsnorm.py, aiter/ops/flydsl/mhc_post_rmsnorm_kernels.py.
   - Has "without post-mix" and "identity pre gate" variants (body line 53) = our form. vLLM #69017 call-site bench (1 MI355X,
     graph, with post): 128/160/192/256 rows 9.90/11.30/11.40/11.77 us; slower than mega_mhc from 288 rows.
   - Port: split table (<=8 blocks 20x8, <=16 16x10, <=24 10x8, <=32 8x5, <=48 5x8), XCD affinity (row block b on XCD b%8),
     bounded split-K wait, 0 scratch / <=234 VGPR. Fastest known at 129-256 rows = our bin M.
3. AKLR #88 (OPEN, head b3b55c3369) GEAK Triton boundary + RMSNorm + MXFP8, one launch with a per-row-tile grid barrier:
   gh repo clone AMD-AGI/AKLR -- --filter=blob:none && cd AKLR && git fetch origin pull/88/head && git checkout b3b55c3369;
   aklr/plugins/sglang/models/deepseek_v4/impls/triton/deepseek_v4_hc_boundary_norm_mxfp8_hidden_size5120/6fba3c36b36d7ee6.json
   (source extracted: research/round2_refs/src_mhc/aklr88_mxfp8_boundary.py, barrier `_arrive_and_wait` :59-74, BLOCK_M 16 /
   BLOCK_K 64 / 2 warps :32-34). vs sglang 0.5.23 chain, TP2: bf16 1.02-1.48x, MXFP8 1.02-1.30x.
   Port: self-resetting grid barrier fusing stats + Sinkhorn + norm; exact 3-term bf16 split of fp32 hc_fn for MFMA.
4. aiter main 826369e9ab HIP `mega_mhc` (aiter/ops/mega_mhc.py:119-145 variant table; csrc/kernels/mega_mhc.cu:2793, :3205
   small_m). Read for split-K counters / last-arrival Sinkhorn only.

## Do NOT copy
- AKLR #88 as is: it loads pre_prev (:223, no None path) and computes the collapse itself; its route falls back on the TP4 AR fusions.
- aiter small_m (#8840) and post192 (#8694) gains: small_m is picked only with post-mix AND pre-mix (mega_mhc.py:879-883), post192
  shares mid256 for no-post calls; neither is in our pin. Their 7.4-8.9 us are post+pre calls, not comparable to ours.
- Gram post+pre (#7181) and AKLR aiter-provider mhc: tables only for hidden 7168/4096, need `aiter.plugin` (absent in our aiter).
- Our r4 KF mhc_seam_mxfp8_decode-1d58a52 (1.20-1.29x vs mega_mhc, T180-384): vLLM post+pre seam semantics; launch choices only.
- Output layout must stay ours: bf16 norm out + MXFP8 E4M3 with row-major E8M0 per 32 (gfx950), part/stat outputs as the AR
  fusions consume them. All "their us vs our us" comparisons above are [I] (different harness and work).

## Non-regression rule
Accept a candidate only if every (T, bin) case in the workset is >= 1.0x vs the production incumbent; report S/M geomean
and the per-T table. Correctness: within the op's existing gate vs incumbent (sglang #51267 reports e8m0 bit-equal - aim for it).
