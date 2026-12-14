# HOT_OPS: DSv4.1-Flash decode (D engine, TP4 attn-DP4 EP4, DSPARK block 5) on SGLang 5d521f0d2a, MI355X

Date 2026-12-02. Node node A (cluster A, job <job>), image lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201
(ROCm 10.0.0, id sha256:324984b577c0). Evidence: [M] measured on GPU here; [C] code/log read; [I] my arithmetic.
Per-step = one DSPARK iteration on one D rank (draft forward + verify forward + eager accept/commit). B = running requests on
the rank; verify rows T = 6B, draft rows 5B (decode_op_shapes.md).

## 0. Bottom line [M]
- The decode step is GPU-bound: summed kernel time per iteration equals the step time to within ~1 ms (tool3: busy 32.9 ms vs
  step 33.3 ms at B32/L128k; calib e2e: VERIFY 33.5 + DRAFT 2.7 = 36.2 ms GPU vs D-log step 37.3 ms at running ~37). There are
  no large launch gaps (everything is in CUDA graphs); eager work outside the forwards is ~0.4-1 ms/step (1-3%).
- VERIFY is 91-92% of the step's GPU time and DRAFT is 7-8%.
- Top-4 op families, by share of step GPU time (bin M, B 21-40): **routed MoE experts 34-36%**, **collectives 17-20%**
  (NCCL grouped reduce-scatter + aiter all-gather), **dense FP8 GEMMs 13%**, **sparse MLA attention 8%**. Next: mHC/norm 6%,
  elementwise 4%, hipBLASLt bf16 (lm_head etc.) 3-4%, wo_a batched 3%.
- Amdahl ceiling for "-33% step" with 2x on the top-4: top-4 = 75% (tool3 B32/L128k) / 70% (calib e2e bs37, incl. draft)
  -> -37% / -35%. **This holds only if collectives also get 2x.** Collective time includes cross-rank waiting (skew), not only
  transfer, so it is not a pure kernel target. Top-4 *compute* families (MoE, dense GEMM, sparse attention, mHC) = 64%
  (B32/L128k) -> 2x gives -32%, just under the bar.
- Only the DSA indexer depends on L: indexer logits+top-k grow from 0.3 ms (L 32k) to 1.4 ms (L 300k) at B40. Every other family
  is flat in L to within noise.

## 1. Sources
| source | what | point(s) | where |
|---|---|---|---|
| e2e calib (calibrated rocprofiler fork ae7c95f4, json-tool window) | D engine of the v226nq nightly c320 2P1D-D4 PD stack (run v200c2); 20 VERIFY steps x 4 ranks; gates: 4 ranks, causality 0, unattributed 0, worst other-frac 1.7%, provisional false | bs median 37/rank (36-38), ctx/req ~250k (D log) | results/calib_v200c2/ (table.md/json, summary.json, calib_families.md, calib_top_kernels.md, aiter_shapes_summary.md, steps/, traces.sha256; traces on node ${NODE_SCRATCH}/dsv41_sgl/s16-v200c2-.../d0/tmp/calib) |
| e2e D log (no profiler) | step = running*accept/gen_tput | v200mp scored window 14:13-14:33: B 1-20 23.6 ms (running 11.9, ctx 163k); B 21-40 34.6 ms (running 31.8, ctx 197k) | results/e2e_v200mp/ (score 187,697.8 tok/s/GPU = v226nq 187,918) |
| tool3 (ported to 5d521f0d2a) | whole DSPARK step, torch.profiler 5 iterations, phase split by step[VERIFY/DRAFT] GPU annotations | grid B {8,16,24,32,40} x L {32k,128k,300k}, accept 3.51 match-expected, OSL 256, synthetic-prefix tail 2048 | results/t3/ (per point result/steps/kernel_table), t3_grid_steptime.md, t3_grid_families.md |
| tool2 (ported) | per-op graph replay roll-up + shape export | L 32k, CONC 32..160 (B 8..40) | results/t2/ (pending at time of writing; see section 6) |
| torch profile of e2e | superseded by calib (first try missed the window, v200mp; v200m2 stopped) | - | - |

Parity (tool3 vs e2e D log, raw step ms) [M]: B32: tool3 33.3 (L128k) / 34.1 (L300k) vs D log 34.6 at running 31.8, ctx ~195k
(-2 to -4%). B~12: tool3 interpolated B8 21.2 / B16 25.8 -> ~23.5 vs D log 23.6. TPOT = step/accept (tool3 accept 3.57 over 72
iterations; serving 3.50).

## 2. Per-family GPU ms per iteration [M]
tool3 (mean of 4 ranks, 5 iterations; families = scripts/kernel_table.py rules, checked against the kernel names):

| family (decode_op_shapes rows) | B8 L32k | B16 L32k | B24 L128k | B32 L128k | B40 L128k | B40 L300k | calib e2e bs37 (V+D) |
|---|---|---|---|---|---|---|---|
| moe_experts (21: mfma_moe1 GEMM1, gemm2_a4w4 GEMM2, moe sort/quant) | 7.94 | 9.67 | 11.07 | 11.82 | 12.40 | 12.49 | 11.69 |
| collective (18, 22, 16; NCCL generic = grouped reduce-scatter, aiter allgather_vec) | 3.20 | 3.74 | 5.33 | 5.67 | 7.36 | 7.25 | 7.28 |
| gemm_fp8_dense (3, 5, 15, 17, 10 wq_b, 16 wkv; Triton afp8wfp8) | 2.47 | 3.33 | 4.15 | 4.43 | 4.85 | 4.86 | 4.80 |
| sparse_attention (13: _sparse_mla + decode reduce) | 1.14 | 1.50 | 2.63 | 2.69 | 2.95 | 2.96 | 2.90 |
| mhc_norm (1, 2, 4: hc_boundary, rmsnorm_sinkhorn, fake-quant, mhc_post/combine) | 1.65 | 1.74 | 1.91 | 2.09 | 2.28 | 2.28 | 2.31 |
| elementwise_misc (torch eager-in-graph ops) | 1.25 | 1.36 | 1.48 | 1.49 | 1.66 | 1.66 | 1.58 |
| gemm_bf16_hipblaslt (lm_head 1x, draft heads, hgemm) | 0.87 | 1.00 | 1.19 | 1.22 | 1.36 | 1.36 | 1.34 |
| wo_a_batched (14: bmm_a8w8_mxscale + inverse_rope_group_quant) | 0.67 | 0.73 | 0.84 | 0.92 | 1.06 | 1.06 | 1.07 |
| indexer_logits_q (10, 11) | 0.18 | 0.20 | 0.39 | 0.48 | 0.58 | 0.98 | 0.68 |
| indexer_topk_select (11c, 12) | 0.13 | 0.12 | 0.19 | 0.21 | 0.24 | 0.42 | 0.48 |
| act_quant / act_silu / router / kv write / copy / sampling / engram / other | 1.55 | 1.78 | 1.77 | 1.83 | 1.92 | 1.93 | 2.05 |
| **total GPU busy** | 21.04 | 25.17 | 30.95 | 32.86 | 36.66 | 37.27 | 36.14 |
| step ms (tool3 p50, unprofiled steps) / D log | 21.14 | 25.54 | 31.42 | 33.33 | 37.19 | 37.93 | 37.3 (D log, running 34-40) |

Full 15-point table: results/t3_grid_families.md. Phase split (VERIFY / DRAFT / outside): t3_grid_families.md bottom rows;
calib: results/calib_v200c2/calib_families.md.

## 3. Top-4 hot ops, shapes per bin [M + C]
Bins: S = B 1-20 (verify T 6..120; graph buckets 1-8, 10..20 step 2), M = B 21-40 (T 132..192 at buckets 22..32, 240 at 40).
MoE/collectives see Tp = max T over the 4 DP ranks (padded to bucket), global 4*Tp rows. L bins only matter for the indexer.

1. **Routed MoE experts** (row 21), 96 local experts of 384, top-6, A8W4 (MXFP8 act, MXFP4 weight).
   Kernels: `mfma_moe1_silu_mul_afp8_wfp4_fp8_t{32x128|64x256}x256..` (GEMM1 [M,5120]x[5120,4608] + SiLU-mul, 40/step;
   tile t32x128 at B8, t64x256 at B32/B40/calib) 170.8 us median at bs37; `gemm2_a4w4_port_..bm{32|64}_bn256_bk128..` (GEMM2
   [M,2304]x[2304,5120], 40/step) 89.7 us; plus opus_moe_sorting x2 + fused_mx_quant_moe_sort (~0.6 ms/step).
   Rows per local expert (balanced) = 4Tp*6/384 = Tp/16: bin S 0.4-7.5, bin M 8-15 (T 132-240). Shares: 36% (B32), 34% (calib).
2. **Collectives** (rows 18, 22, 16): `ncclDevKernel_Generic_1` 45-50 calls/step (grouped ncclReduce = MoE reduce-scatterv
   [4Tp,5120]->[Tp,5120], plus engram/int gathers) 98.5 us median at bs37 (4.5 ms/step); `aiter::allgather_vec<bf16,4>` 40/step
   (MoE dispatch all-gather [Tp,5120]x4) 55.5 us (2.3 ms/step). Includes waiting for the slowest rank.
3. **Dense FP8 GEMMs** (Triton `_gemm_afp8wfp8_kernel`, aiter a8w8_blockscale group32 table), 5 per layer x 40 + indexer wq_b
   x8 + engram wkv x2. Shapes (N x K, from AITER_LOG_TUNED_CONFIG in the D log, M = 6B or 5B): wqkv_a 1792x5120, wq_b 32768x1280,
   wo_b 5120x8192, shared gate_up 4608x5120, shared down 5120x2304, indexer wq_b 4096x1280, engram wkv 25600x6144; draft: 1280x5120
   (**untuned for every M: "not found tuned config ... default config"**), 512x5120, 1536x5120, 5120x15360 (kv inject main_proj).
   Bf16 (aiter flydsl hgemm): router 384x5120, weights_proj 32x5120, index wk 128x5120. Full list: aiter_shapes_summary.md.
   Per-kernel at bs37: 1.12 / 1.00 / 0.83 / 0.55 / 0.54 ms per step for the five 40-call GEMMs (calib_top_kernels.md).
4. **Sparse MLA attention** (row 13): `_sparse_mla_BLOCK_M_{16|32}_BLOCK_K_64_HEAD_SIZE_512..FP8_DSV4_MLA_ROPE_SEPARATE` (Triton,
   not the aiter gluon path guessed in decode_op_shapes), 40/step, 71.7 us median at bs37; + `_gfx_sparse_decode_reduce`.
   q [T,64,512], 128 SWA + 512 compressed slots per row. BLOCK_M switches 32 -> 16 between B16 and B24 and back to 32 at B40;
   sparse-MLA ms/step at L128k 1.47 (B16) -> 2.54 (B24), 2.65 (B32), 2.91 (B40). [Corrected 2026-12-04 in the handoff copy from
   `results/t3/t3g_b*_l128k/kernel_table.txt`; the original sentence said "16 -> 32" and "1.5 -> 2.6 ms".]

Fusable chains (adjacent kernels in the same layer, all in graph) [M kernel sequence, I fusion]:
- mHC boundary: `_hc_boundary_partial` (80/step) + `_rmsnorm_sinkhorn` (80) + `_rmsnorm_fake_quant_fp8` (40) + `mhc_post` -> 2.1-2.3 ms.
- MoE front end: allgather_vec -> router hgemm (384x5120) -> `topk_gating` -> opus sorting x2 -> `fused_mx_quant_moe_sort` -> moe1
  (sort + quant + gating ~1.3 ms/step besides the GEMMs).
- Activation quant into the next GEMM: `_mxfp8_quant` (42/step), `dynamic_per_group_scaled_quant` (40), `_silu_and_mul_clamp`
  (shared expert, 40) -> ~0.7 ms/step.
- wo_a: `inverse_rope_group_quant` (40) + `bmm_a8w8_mxscale` (40) -> 0.95 ms/step.

## 4. Where the sources disagree, and why [M]
- Kernel variants depend on the graph bucket: tool3 B32 runs `_sparse_mla_BLOCK_M_16` and `bmm_a8w8_mxscale_t96x64x256`; calib at
  bs 36-38 (bucket 40) runs BLOCK_M_32 and `t128x64x128`. Compare at equal buckets (tool3 B40 ~ calib): totals 36.7 vs 36.1 ms.
- Collectives: e2e 7.3 ms vs tool3 B40 7.4 ms vs tool3 B32 5.7 ms; the jump at B24 and B40 tracks the bucketed Tp. In e2e B differs
  per rank (Tp = max), so the MoE and collective time follows the busiest rank.
- Indexer: e2e ctx ~250k gives 1.16 ms (logits 0.68 + top-k 0.48); tool3 B40 L128k 0.82 / L300k 1.40. Consistent with L-scaling.
- The kit's calib_table buckets (moe_mxfp4 / dense_gemm / misc) put GEMM2 of the MoE into dense_gemm and sparse MLA into misc; the
  families above re-map the same kernels with scripts/kernel_table.py rules (calib_families.md).
- Earlier prep question "where do the unattributed ~14.6 ms of the 33.3 ms step go": there is no unattributed time in either profile;
  the GPU is busy for ~99% of the step (section 0).

## 5. Caveats
- tool3 uses synthetic random-byte prefixes (prefix-hit path) + a 2048-token real tail, uniform B and L on all ranks, balanced
  shapes; e2e ranks differ in B and L. The calib window ran with the profiler loaded (overhead not measured, not a score).
- tool3 per-point profiles are 5 iterations (torch.profiler, record_shapes); step time is from unprofiled iterations.
- t3p_b32_l128k (34.96 ms) ran while the profiler fork was compiling with 48 jobs on the host; t3g_b32_l128k (33.33 ms) did not.

## 6. tool2 (per-op roll-up) [M]
Run t2m4_l4k: ISL 4096 (L only moves the indexer; at L 32k the MTP real-prefill bootstrap ran out of SWA on 5d521f0d2a, PORTING
18 + t2m2/t2m3 logs), CONC 32..160 (B 8..40), balanced routing, per-op graph replay, rank max. Reports: results/t2/t2m4_l4k/*.md,
table results/t2_perop_l4k.md. Roll-up / forward ratio 0.985-0.995 at every B.

| op row (ms per step) | B8 | B16 | B24 | B32 | B40 |
|---|---|---|---|---|---|
| mlp.experts (routed MoE) | 11.05 | 11.34 | 12.29 | 12.51 | 12.65 |
| layer.<rest> (mHC boundary + row transport + collectives) | 5.01 | 6.38 | 8.15 | 8.57 | 10.92 |
| attn.<rest> (sparse MLA + wo_a + norm/rope/kv write) | 1.84 | 2.26 | 3.28 | 3.33 | 3.59 |
| draft model | 1.22 | 1.35 | 1.48 | 1.68 | 1.82 |
| mlp.shared_experts (4608x5120 + 5120x2304 + SiLU) | 0.81 | 1.04 | 1.18 | 1.28 | 1.57 |
| attn.wo_b (5120x8192) | 0.74 | 1.01 | 1.37 | 1.48 | 1.51 |
| attn.wq_b (32768x1280) | 0.43 | 0.64 | 0.86 | 0.89 | 1.00 |
| attn.wqkv_a (1792x5120) | 0.30 | 0.34 | 0.46 | 0.48 | 0.51 |
| mlp.gate (router 384x5120 bf16) | 0.27 | 0.33 | 0.45 | 0.47 | 0.50 |
| attn.sources (compressor + indexer) / engram / logits / topk | 0.86 | 0.98 | 1.13 | 1.19 | 1.34 |
| forward time (sum of graph forwards) | 22.42 | 25.28 | 30.05 | 31.23 | 34.36 |

Agreement / disagreement with tool3 and calib:
- Families agree at B 24-40 (MoE 12.3-12.6 tool2 vs 11.1-12.4 tool3 vs 11.7 calib; sparse MLA kernel 2.5 ms at B32 in both tools).
- **MoE at small B disagrees: tool2 11.05 ms vs tool3 7.94 ms at B8.** tool2 forces balanced routing (every one of the 96 local
  experts gets rows, so all expert weights are read even at T=48), tool3 uses the model router on random token ids. Which one the
  served traffic looks like at B<=20 is not measured (the calib window was at bs ~37); the measurement that would settle it is a
  calib window at D running ~8-16 (or the D-log expert-touch count). Until then bin S MoE cost is a range, 7.9-11.1 ms.
- Per-op GEMM attribution (tool2) for the dense FP8 family at B32: wo_b 1.48, shared experts 1.28 (two GEMMs + SiLU), wq_b 0.89,
  wqkv_a 0.48 ms/step; router bf16 0.47; engram 0.34; lm_head (logits) 0.27.
- The draft 1280x5120 GEMM uses aiter's default (untuned) config at every M (section 3); its time is inside "draft model".
