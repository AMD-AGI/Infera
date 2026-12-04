# Dense MXFP8 GEMM round 2 steering (wo_b 5120x8192, gate_up 4608x5120, wq_b 32768x1280, down 5120x2304, wqkv_a 1792x5120)
Round 1 independent re-measure: 1.05x (bin S, M 6-120) / 1.09x (bin M, M 126-240). Goal >= 2x per bin; every case >= 1.0x.
Incumbent: aiter 581579ab Triton `_gemm_afp8wfp8_kernel` (fp8 A + e8m0 [M,K/32], plain W + 32x32-block e8m0, bf16 out).
Sources: research/round2_refs/gemm_refs.md + gemm_review.md (all items below CONFIRMED there unless marked [I]).
Scope = the GEMM kernel only; collectives and act-quant fusion are out of this round.

## Clone (read-only, blobless)
  git clone --filter=blob:none --sparse https://github.com/ROCm/aiter && cd aiter && git checkout 826369e9a &&
  git sparse-checkout set aiter/ops aiter/configs/model_configs
  git clone --filter=blob:none --sparse git@github.com:AMD-AGI/AKLR.git && cd AKLR && git checkout 7ce3f94 &&
  git sparse-checkout set harness/skills/kernel-optimization-book/gemm

## Read first
1. aiter #8607 (merged d86af2d84) `aiter/ops/flydsl/kernels/mxfp8_gemm_decode_splitk.py` header :1-22, `row_config` :67,
   compile :79. gfx950 MXFP8 decode GEMM: no LDS staging, W block = one contiguous 1 KB non-temporal `buffer_load` of the
   (16,16)-preshuffled weight, A read per lane from its own row, `v_mfma_scale_f32_16x16x128_f8f6f4`, scale dwords packed in
   registers with op_sel so loads keep their lookahead, deterministic fp32 slabs [KS,M,N] (KS 1,2,3,4,6) summed in order.
   Measured (PR, graph, ABAB, 8 rotated weight sets): whole chain -28.1% @1 row ... -8.7% @128; GEMM alone not reported.
   This file is only the 65-128 row split-K tier.
2. aiter FlyDSL mxpsh/bmm route (already in our 581579ab): `aiter/ops/flydsl/mxscale_preshuffle_kernels.py:572`,
   `aiter/ops/flydsl/kernels/gemm/mxscale_preshuffle.py`, `.../bmm_a8w8_mxscale_gfx950.py`, tile map
   `aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv` (rows for all 5 of our N,K with
   32x32 W scale, M 1..256; padded-M lookup `gemm_op_common.py:13-23`). Tuner us, Triton -> mxpsh at M240: wo_b 33.9 -> 26.6
   (1.27x), gate_up 23.6 -> 18.1 (1.30x), wq_b 21.9 -> 18.7 (1.17x), down 12.9 -> 9.7 (1.33x), wqkv_a 12.4 -> 11.0 (1.13x);
   at M16 1.04-1.31x. Tuner warm/cold conditions unknown. Use the per-M tile / split-K choices as a measured starting map.
3. aiter #8975/#8582 `aiter/ops/flydsl/kernels/mxfp8_gemm_4wave.py:880`: in-kernel 32x32 w_scale read (`_w32`, op_sel,
   bit-exact), 4-wave layout (half the LDS bytes per MFMA vs 8-wave 2x4), `buffer_load ... lds` two K-steps ahead,
   per-wave LDS-transpose epilogue. Port the 32x32 scale read and the lookahead; the tuner chose 4-wave for our shapes
   only at M >= 800 (0 of the M <= 256 rows), so do not port its 256x256 tile.
4. AKLR `harness/skills/kernel-optimization-book/gemm/small_m.md` (+ grid_pricing.md, wait_free_fold.md): time with cold B;
   classify streaming vs latency-bound before split-K (split-K +17-19% slower on a streaming row, 16-40% faster on
   latency-bound rows); count workgroups against the 256-CU round (246 -> 264 WGs cost +50%); no split that waits on another.

## Ideas to port, per case [I = classification from B sizes 42/24/42/12/9 MB]
- down, wqkv_a (all M) and every shape at M <= 64: latency-bound [I] -> #8607 register-direct W streaming + ordered
  split-K slabs, with the 32x32 scale read from #8975 (our W scale is 32x32, not 1x32).
- wo_b / gate_up / wq_b at M >= 120: streaming [I] -> keep split-K off or minimal, raise bytes in flight (non-temporal
  1 KB W loads, 2-step lookahead), pick a grid that fills whole 256-CU rounds; start from the mxpsh CSV tile per M.
- Incumbent achieved weight BW (forge/RESULT.md 08:56Z): wo_b 3.9 -> 1.3 TB/s (M6 -> M240), wq_b 4.4 -> 2.1, gate_up
  3.0 -> 1.2, down 1.8 -> 1.1, wqkv_a 1.6 -> 0.9. 2x on each case means ~2x these numbers.

## Do NOT copy
- #8607 W-scale order (`shuffle_scale_a16w4`, 1x32) and its hardcoded N2560 K6144 / row_config: shapes and scales differ.
- AKLR #255 hsaco (DSv4-Pro): fp8 with 128x128 f32 block scales, code objects only; study the m-bucket/split-K plan only.
- SGLang `smallm_fp8_blockscale_gfx950` HIP: 1x128 act / 128x128 W scales, M <= 32, none of our N,K.
- AKLR #296 contract set: no kernels; only wo_b, wq_b, wqkv_a match (`n2304_k5120` is not our down).
- Any (16,16) W preshuffle changes the workset weight input: it is a load-time transform that needs leader sign-off on the
  workset contract before it counts; scales stay compact row-major on the mxpsh route (SGLang `fp8_hip.py:66-71`).

## Targets and rules
- Bin S (M 6-120): 1.05x -> >= 2.0x geomean; bin M (M 126-240): 1.09x -> >= 2.0x geomean.
- Checkpoint: each case at least matches the mxpsh tuned-table speedup above (1.13-1.33x at M240) before chasing 2x;
  tool3 will A/B the mxpsh route separately; if it holds cold it becomes the incumbent and targets re-base on it.
- Non-regression: every (op, M) case >= 1.0x vs incumbent under cold rotated weights; a commit with any case < 1.0x is
  not a candidate even if the geomean improves. Correctness gate unchanged.
