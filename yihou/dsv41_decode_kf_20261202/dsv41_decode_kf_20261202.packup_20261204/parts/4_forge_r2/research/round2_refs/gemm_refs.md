# Dense MXFP8 GEMM references for DSv4.1 decode (round 2), 2026-12-03

Our op: aiter 581579ab Triton `_gemm_afp8wfp8_kernel` (group32 path; `_triton_kernels/gemm/basic/gemm_afp8wfp8.py:44` at
581579ab, `:48` on main), A = fp8 e4m3 [M,K] + e8m0 [M,K/32], W = fp8 [N,K] plain + **32x32-block** e8m0 scales, bf16 out.
Shapes N x K: wo_b 5120x8192, gate_up 4608x5120, wq_b 32768x1280, down 5120x2304, wqkv_a 1792x5120; M = 6..240.
Sources read: aiter blobless clone `src_gemm/aiter` (main = 826369e9a, 2026-12-03T10:14Z; 679 commits after 581579ab),
AKLR clone `../aklr_clone` (7ce3f94), SGLang `../sgl5d5`, PR bodies via `gh pr view`. Tables extracted to
`src_gemm/csv/` (g32_581.csv, mxpsh_581.csv, mxpsh_main.csv). [I] = inference. [ND] = not determined.
The Triton kernel and its configs are essentially unchanged on aiter main (diff 581579ab..main: 8+/76- lines, no new
configs), so newer aiter brings nothing for the Triton path itself.

## Ranked references

### 1. aiter FlyDSL MXFP8 bpreshuffle route (`mxpsh` + `flydsl_bmm_mxfp8`), already in our aiter 581579ab
- Where: dispatch `aiter/ops/flydsl/mxscale_preshuffle_kernels.py:572` (`run_gemm_a8w8_mxfp8_gfx950`, main), kernels
  `aiter/ops/flydsl/kernels/gemm/mxscale_preshuffle.py` (2036 lines), `aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py`
  (1305 lines); tuned rows `aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv`
  (gfx950 rows for **all 5 of our N,K with w_scale_block 32x32**; our M values in this table are the same at 581579ab and main).
- SGLang reaches it only with `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE=1` (default False, `sgl5d5/python/sglang/srt/environ.py:2301`;
  route `python/sglang/kernels/ops/gemm/mxfp8_aiter_gfx95.py:20-59`, `isBpreshuffled=weight_preshuffled`). Our kit does not set it
  (prep/GEMM_TUNE_LIST.v2.md:24).
- Measured (aiter tuner `us` columns; group32 Triton table vs mxpsh table, both gfx950 at 581579ab; tuner timing
  conditions not read, warm/cold weight [ND], two different tuners):

  | N x K | M16 | M48 | M96 | M144 | M192 | M240 |
  |---|---|---|---|---|---|---|
  | wo_b 5120x8192 | 10.9 -> 10.5 | 14.0 -> 13.9 | 19.9 -> 16.8 | 24.8 -> 19.3 | 24.8 -> 21.9 | 33.9 -> 26.6 (1.27x) |
  | gate_up 4608x5120 | 8.5 -> 7.1 | 10.7 -> 10.2 | 15.0 -> 11.7 | 16.9 -> 13.1 | 17.5 -> 15.3 | 23.6 -> 18.1 (1.30x) |
  | wq_b 32768x1280 | 9.2 -> 8.6 | 10.5 -> 9.7 | 13.4 -> 11.7 | 17.5 -> 14.7 | 18.7 -> 15.0 | 21.9 -> 18.7 (1.17x) |
  | down 5120x2304 | 6.3 -> 4.8 | 7.4 -> 6.4 | 9.7 -> 7.2 | 10.4 -> 7.9 | 10.1 -> 8.7 | 12.9 -> 9.7 (1.33x) |
  | wqkv_a 1792x5120 | 6.2 -> 5.2 | 7.4 -> 7.1 | 8.9 -> 7.7 | 10.3 -> 9.5 | 11.1 -> 10.3 | 12.4 -> 11.0 (1.13x) |

  The tuned table has M = 16, 32, 48, 64, 96, 128, 144, 160, 192, 224, 240, 256 for these shapes; M=6/12/24/30 rows absent
  in both tables (heuristic fallback there [ND]).
- Selected kernels at M>=96 are `flydsl_mxpsh_{32..96}x{64..256}x{128..512}` with sk1 (sk4 for wo_b M224/240) and
  `flydsl_bmm_mxfp8_mfma_t{48..256}x{64,128}x{128..512}` with sk1-4 (e.g. wo_b M240 `mxpsh_96x256x128..._sk4`).
- Gap to ours: same dtype/scales; needs W in aiter (16,16) shuffle and shuffled scales (load-time transform).
- Forge takeaway: (a) A/B this route with tool3 before or beside the campaign (it is a config switch, not a kernel);
  if it holds cold, it becomes the incumbent and the 2x target moves; (b) the per-M tile/split-K choices in the CSV are a
  measured tile map for our exact N,K. Licence MIT (aiter).

### 2. aiter #8975 (merged 2026-12-03, 22c18880b) + #8582 (merged 2026-11-26, 2dfb2a2af): persistent 4-wave MXFP8 GEMM; neither is in 581579ab
- `aiter/ops/flydsl/kernels/mxfp8_gemm_4wave.py:880` (`compile_mxfp8_gemm_4w`, 1572 lines), backend
  `aiter/ops/flydsl/gemm_a8w8_mxfp8_4wave.py`. #8975 adds an in-kernel **32x32 w_scale** read (`_w32`, bit-exact with host
  expansion) and batched wo_a; switches the DSv4.1 gfx950 32x32 rows to it.
- Measured (PR bodies, MI355X): #8975 prefill M=16384: wq_b 32768x1280 +20.1% TFLOPS, wo_b 5120x8192 +8.2%, gate_up +12.4%;
  "M <= 512: 30 rows +2.6% to +7.9%". #8582 N6144 K8192 M 2048-32768 -11..-22% vs the best 8-wave kernel (graph, 8 cold copies).
- Gap: designed for large M (256x256 tile; needs N%256==0, K%256==0, K>=512; all 5 of our shapes qualify). At M<=240 one
  256-row tile per N strip gives 7-128 workgroups on 256 CUs [I: starvation].
- Forge takeaway: the 4-wave layout (a wave reads half the LDS bytes per MFMA of the 8-wave 2x4), `buffer_load ... lds`
  two K-steps ahead, the 32x32 scale read with op_sel, the per-wave LDS-transpose epilogue. MIT.

### 3. aiter #8607 (merged 2026-11-30, d86af2d84): MXFP8 split-K decode GEMM, not in 581579ab
- `aiter/ops/flydsl/kernels/mxfp8_gemm_decode_splitk.py:79` (403 lines; header lines 1-22 give the design). Hardcoded
  N2560 x K6144 (MiniMax-M3.1 QKV), KS in {1,2,3,4,6}, row configs per M (`row_config`, :67).
- Design: no LDS staging; a W block is one contiguous 1 KB `buffer_load` of the (16,16)-preshuffled weight, non-temporal;
  A read per lane from its own row; `v_mfma_scale_f32_16x16x128_f8f6f4`; fp32 partial slabs [KS,M,N] reduced in order.
- Measured (PR body, graph, ABAB, 8 rotated weight sets): the whole chain (quant + GEMM + norm/RoPE/insert) vs the plain chain
  -28.1% at 1 row, -19.3% at 32, -10.4% at 64, -18.3% at 96 (split-K tier), -8.7% at 128. The GEMM alone was not reported [ND].
- Gap: one shape; W scales in `shuffle_scale_a16w4` 1x32 order (32x32 needs #8975's read or expansion).
- Forge takeaway: the closest gfx950 MXFP8 design to our latency-bound M (wqkv_a, down, and small-M rows of the others):
  register-direct W streaming plus deterministic split-K slabs. Technique credited to amd-kernels `mxfp8_gemm_decode.py`
  (repo not checked). MIT.

### 4. AKLR #255 (merged 2026-11-22): DeepSeek-V4-Pro TP8 decode FP8 GEMMs (precompiled hsaco)
- `aklr/plugins/aiter/provider/gemm/impls/hsaco/gemm_a8w8_blockwise_scaled_b_shuffled_{n2048_k7168,n8192_k1536,n7168_k2048}/*.json`
  (kernel.py + codeobjects.py holding code objects; no kernel source).
- Measured (PR body, `graph/baseline`, aiter a0c4b69 v0.1.29 CK baseline, MI355X, m 7-224): q_a/kv n2048 k7168 1.23-2.00x,
  q_b n8192 k1536 1.17-1.91x, wo_b n7168 k2048 1.08-1.79x (wo_b 1.26x at m 210/224).
- Gap: fp8 with **128x128 f32** block scales, not MXFP8 32; weight (16,16) shuffle like #1; baseline is an older CK kernel.
- Forge takeaway: one code object per m bucket, split-K for m >= 14 with counters that every launch leaves at zero
  (one launch, no separate reduce); only disassembly can be studied. Licence MIT.

### 5. AKLR kernel-optimization-book `harness/skills/kernel-optimization-book/gemm/small_m.md` (599 lines; also wait_free_fold.md, grid_pricing.md)
- Measured rules (bf16, gfx950): time with cold B (>MALL, explicit copy count); classify each call site as streaming vs
  latency-bound before split-K (split-K +17-19% slower on a streaming row, -16..-40% on latency-bound rows, §2); count
  workgroups against the 256-CU round (246 -> 264 WGs was +50%, §3); no split-K that waits on another split (§4).
- Forge takeaway: wo_b/gate_up/wq_b at M>=120 are streaming rows; down/wqkv_a are latency-bound [I from B sizes 42/24/42/12/9 MB].

### 6. AKLR `deepseek_v4_wo_a_mxfp8@1.0` Triton (merged, route via #429)
- `aklr/plugins/sglang/models/deepseek_v4_wo_a/impls/triton/deepseek_v4_wo_a_mxfp8_strided_rows_n_groups4_o_lora_rank1024_group_dim4096/d08fb4016110cb9b.json`
  (kernel.py embedded). 1.56/1.58/1.94x (min/med/max, 17 passed, n_tokens 5..60) vs sglang `batched_gemm_bf16_fp8_grid`.
- Gap: batched wo_a with fused per-32 output quant, not our dense GEMMs. Takeaway: a Triton MXFP8 output-quant epilogue
  for chaining into the next GEMM. MIT.

### 7. Lower relevance
- AKLR #296 (open, head 4486b23c): 31 `deepseekv41_mxfp8_linear` definitions, **no kernels**, incl. n5120_k8192, n32768_k1280,
  n1792_k5120, n2304_k5120 and x_scale fp8 variants, from InferenceX AgentX captures: a ready contract/workload set for validating
  a Forge kernel at real row counts.
- hipBLASLt MX scaling: `HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0` (rocm-libraries@ef6dff3d
  `projects/hipblaslt/library/include/hipblaslt/hipblaslt.h:455`), exposed in aiter `aiter/ops/gradlib.py:36`. 1x32 scales on
  both operands; no measured number at our shapes [ND]. A cheap extra baseline only.
- aiter #8296 (merged 2026-11-20, not in 581579ab): DSv4.1 FlyDSL mxfp8 tuning on our N,K, but gains at M >= 288 (+4..+17%);
  its decode gains (+33% avg, M 1-256) are on N640 / 5120x320 / 5120x1024, not our shapes.
- SGLang `smallm_fp8_blockscale_gfx950` HIP (`sgl5d5/python/sglang/kernels/ops/gemm/smallm_fp8_blockscale_gfx950/smallm_fp8_blockscale_gemm.hip`,
  115 lines): activation quant fused into a small-M FP8 GEMM (M <= 32, 1x128 quant, 128x128 W scale). Idea for the
  "fuse act-quant" follow-up only. Apache-2.0.
- AKLR #426 (merged 12-02): Kimi-K3.1 indexer bf16 Triton GEMMs n128/n32 k7168, m 1-16, 1.03-2.38x: bf16 and narrow N; far from ours.

## Suggested order for Forge
1. tool3 A/B: Triton group32 vs #1 (env + preshuffled weights) per op at M 6..240, cold rotated weights.
2. If #1 holds, use it as the incumbent; give Forge #3's register-direct split-K design for latency-bound rows and #2's
   4-wave/LDS-lookahead/32x32-scale read for the streaming rows (wo_b/gate_up/wq_b at M >= 120), the #1 CSV as a tile map,
   and #5's measurement rules.
