# MoE round 2 steering (routed experts A8W4, EP4: 96 local of 384, top-6, H5120 I2304, gfx950)
Round 1 independent re-measure: 1.04x (bin S) / 1.06x (bin M). Goal >= 2x; every case >= 1.0x. Sources: research/round2_refs/moe_refs.md + moe_review.md.
Scope this round = the experts kernel only (sort + GEMM1 + SiLU + requant + GEMM2 + combine). Do NOT fold in all-gather /
reduce-scatter / MORI dispatch: collectives are parked until Forge stops (user decision 2026-12-03).

## Where the time goes (forge/RESULT.md, MoE run v4, cold rotated weights, 18.80 MB per touched local expert)
- Real AgentX routing touches 5-44 of 96 experts; incumbent reaches only 27% (B1) and 49-61% (B2-40) of 8 TB/s.
- Same kernel on uniform routing reaches 71-79%. [I] loss sits in partly-filled experts / small per-expert row counts.
- Stage 2 is an atomic kernel (non-deterministic, 41-68 dB eager-vs-eager); graph guard = gate 30 dB for this op.

## Read first (#12, #8623: Apache-2.0; AKLR: MIT/Apache at repo root)
1. Inferact/amd-kernels PR #12 (merged 03198037), routed experts, same H/I/top-6/A8W4/weight layout as ours:
   git clone --filter=blob:none --sparse https://github.com/Inferact/amd-kernels && cd amd-kernels &&
   git checkout 5f73434 && git sparse-checkout set amd_kernels/moe
   - amd_kernels/moe/mxfp4_h5120_i2304_e48_top6/kernel.py :236 _gemm1_tile, :483 _gemm2_tile, :673 _combine_tile,
     :801 compile_experts, :891 compile_sort; host.py:20-30 per-T tile table (DISPATCH, config_for).
   - Measured (README, 1 MI355X, graph replay, weights beyond LLC, T 16-768): vs aiter FlyDSL a8w4 fused_moe
     1.07-1.23x uniform, 1.03-1.14x skewed; 6.0-6.6 TB/s = 84-92% of the 7.15 TB/s measured ceiling.
   - Fused EP8 package README (same PR, fused_ep_mxfp4_..._ranks8/README): phase analysis, 87-94% of HBM inside the GEMM
     loops but 71-77% whole call; loss = idle HBM at arrival / tail / first tile. Read for the analysis, not the comm code.
2. ROCm/aiter PR #8623 (merged 333b78da), MegaMoEV2 ring GEMM cores, tuned for exactly our layout (4, 96, 5120, 2304):
   git clone --filter=blob:none --sparse https://github.com/ROCm/aiter && cd aiter && git checkout 333b78da &&
   git sparse-checkout set aiter/ops/flydsl/kernels/mega_moe
   - gemm_ring.py:192 make_ring_gemm1, :486 make_ring_gemm2 (async LDS-DMA A ring, weight loads interleaved with MFMA,
     unrolled K, in-register SwiGLU + quant); mega_moe_config.py:1499 _tune_v41_flash_ep4_small, :1531 _ep4_large.
   - mega_moe_small_m.py:745 _use_direct_fixed_slot (fixed-slot per-expert placement), :755 compile_mega_moe_stage1.
   - Its 1.45-3.29x EP4 numbers are fused-vs-staged incl. dispatch/combine; experts-only vs amd-kernels #12 is 0.93-1.18x.
3. AKLR (MIT/Apache) aklr_clone @ 7ce3f94, `aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_interleave_has_expert_mask_*_n_experts96_topk6_inter_dim3072_global_experts384/d2b807e1d9f19a38.json`:
   EP-mask 96/384 top-6 kernel, 3.28x at 1 token falling to 1.09x at 32 tokens (H7168 I3072). Latency-regime ideas only.

## Port to our shapes
- GEMM1 epilogue writes MXFP8 (e4m3 + e8m0/32) directly in GEMM2's operand layout: no requant launch between GEMMs.
- Per-token slot buffer + ordered combine instead of atomic stage 2 (deterministic; removes atomic contention).
- Row-count-aware tile table: pick block rows (16-128), ring depth, 4/8 waves from rows-per-touched-expert, which at real
  routing is small (4*Tp*6 rows over 5-44 experts). Our 4*Tp = 24..960 tokens, inside #12's n <= 1024.
- Keep HBM busy from the first cycle: issue weight loads for the next touched expert before the current tile finishes;
  schedule CTAs only over touched experts (persistent grid), early GEMM2 CTAs per #8623.
- Ring GEMM structure from gemm_ring.py for the weight stream (the op is weight-bandwidth bound at all our B).

## Do NOT copy
- #12's `NE_MAX = 63` (kernel.py:43): sort scan / counters must be widened to 96 local experts; its E48 tile table is a
  starting point only, re-tune for E96 and real routing.
- Any MORI / shmem / IPC / symmetric-heap code from #8623 or the fused EP8 package (out of scope this round).
- AKLR ref 3 specifics: bf16 input with in-kernel quant, swiglu_limit 10, H7168/I3072, 32-token cap. Our inputs arrive
  as MXFP8 + e8m0; verify gate/up order of our shuffled w1 before reusing any interleaved-gate_up epilogue.
- "Fold the routing sort into moe1": AKLR KB few_tokens.md E10 (:175) shows it LOST on a wide stage 1 (inter 3072:
  80.7 vs 45.7 us at 8 tokens); our GEMM1 N = 4608 is the wide case. Try only as a measured A/B, last.
- Weight layout must stay aiter shuffle_weight_a16w4 / shuffle_scale_a16w4 (production fp8.py:2868-2885; #12 and #8623
  consume it as-is). No re-layout of weights at load.

## Targets (real-routing cases; arithmetic from RESULT.md touched experts x 18.80 MB)
- Bandwidth floor to aim at: >= 6.4 TB/s on touched-expert bytes (what #12 reaches at T 16-192).
  => bin S geomean ~1.48x (B1 ~2.9x, B20 ~1.6x), bin M geomean ~1.47x (1.34-1.62x).
- Stretch 7.15 TB/s: S ~1.65x, M ~1.64x. >= 2x on bin M is not reachable by bandwidth alone; it needs fewer bytes or the
  deferred collective fusion. Report achieved TB/s per case with every candidate.
- Uniform cases: currently 71-79%; must not drop (>= 1.0x each).

## Non-regression rule
Every workset case (uniform and real routing, bins S and M) >= 1.0x vs the incumbent; SNR >= 30 dB gate; no NaN; graph
replay must match eager. A candidate with any case < 1.0x is not a keep, regardless of geomean.
