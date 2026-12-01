# Q5 - Why SGLang a4w4 prefill MoE is slower than SGLang a8w4 and than vLLM's a4w4 MoE (2026-11-30)

Tags: [FH] = I read the log line / trace / code line given; [2H] = arithmetic, inference or another file's claim.
Paths: R = crusoe `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs`; L = crusoe `.../llying_repro/w/logs/pd1p1d-c640-r4-a4w4p-1124T1544`;
S = `debug/sgl6be/python/sglang/srt`; V = `../dsv41_vllm_pd_20261119/source/vllm/vllm`. Nothing was run on GPUs; traces were parsed
read-only on the login node (inline python, no file written).

## 1. Answer
- The a4w4 regression is a stage-1 kernel problem, item (3)/"other", not EP and not comm:
  - a4w4 stage 1 `mfma_moe1_silu_mul_afp4_wfp4_fp4_t128x128x256_pm1_fp4q_sort_async_xcd4_v2out_v33` = 5.98 ms/layer (all 4 ranks
    5.56-6.24 ms, 160 calls each), vs a8w4 stage 1 2.59 ms + separate fp8 quant. Stage 2 in a4w4 is fine (1.15 ms/layer port
    kernel, vs 1.70 ms a8w4). [FH, section 3]
  - Same layer work, so the a4w4 stage-1 kernel runs ~2.3x slower than the a8w4 stage-1 kernel and ~4.5x below vLLM's
    a4w4 stage-1 (port) throughput per FLOP. [2H arithmetic on FH durations, section 4]
  - Comm is unchanged between the two SGLang runs: nccl 175.3 vs 172.9 ms/step. [FH]
- What differs in the call (FH log keys): SGLang looks up (M tier 32768, N 5120, I 2304, E 96, topk 6) for an actual M = 65,536
  gathered rows with a 96/384 expert mask; the 32768-tier E=96 row was tuned for 32768 x 6 routes all on 96 experts
  (~2048 rows/expert), our call has ~1024 rows/expert, and the launch grid is sized for all 393,216 routes (3/4 of M-blocks have no
  local rows). vLLM looks up (32768, 5120, 1152, 384, 6) for M <= 32,768 with no mask - an exact tier match - and aiter routes it to
  the separate `gemm1/gemm2_a4w4_port` family. Which of these (tier/row mismatch, masked-grid overhead, the non-port FlyDSL afp4
  stage-1 kernel itself) causes the 2.3x is NOT established; it needs an op bench (section 6).
- EP strategy (1): vLLM is not EP. It is DP2 + MoE-TP2 (all 384 experts per rank, inter 1152 per rank), AG+RS over 2 GPUs. SGLang is
  EP4 (96 experts per rank, inter 2304), AG+RS over 4 GPUs. At matched load (16k tokens per rank on every rank) both do the same
  routed FLOPs per rank [2H, moe.md section 3]. EP4 adds expert-load variance (COMM.md: RSv skew 26.3 ms/step) but that is a comm-
  skew effect, identical for a8w4 and a4w4 runs.
- Communication (2): both engines use AllGather + ReduceScatter, bf16 wire; neither uses all-to-all/dispatch-combine at P. The only
  structural difference not ported: vLLM routes (router GEMM + top-k) on LOCAL rows before the AG and all-gathers ids/weights with
  the hidden; SGLang routes on the 65,536 gathered rows (router GEMM 4.3 ms/step + top-k 1.7 ms/step). That is ~4-5 ms/step and is
  the same in a8w4 and a4w4. [FH code + trace, COMM.md 1.2, moe.md O4]

## 2. vLLM reference P (run pd1p1d-c640-r4-a4w4p-1124T1544) [FH]
- `L/prefill.cmd`: `--tensor-parallel-size 1 --data-parallel-size 2 --max-num-batched-tokens 16384 --moe-backend aiter`,
  env `VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1 VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`, HIP_VISIBLE_DEVICES=0,1.
  No `--enable-expert-parallel`, no `--all2all-backend` (string search: False/False).
- `L/prefill.log:68` `Using AgRsAll2AllManager all2all manager.`; `:172` `Detected DP deployment with no --enable-expert-parallel.
  Falling back to AllGather+ReduceScatter dispatch/combine.` (source `V/model_executor/layers/fused_moe/all2all_utils.py:219-231`:
  dp_size > 1 and no all2all kernels -> naive_dp_ep AG/RS prepare-finalize).
- `L/prefill.log:185` `moe | 40 | AiterMxfp4Experts [w=mxfp4, a=none] | layers.[0-39].ffn.experts.routed_experts`.
- `L/prefill.log:236` `[fused_moe] using 2stage (kernelName1='flydsl_mxmoe_g1_a4w4_128x256x256_xcd2',
  kernelName2='flydsl_moe2_layout_afp4_wfp4_bf16_t128x128x128_atomic_sbm128') for ('gfx950', 256, 32768, 5120, 1152, 384, 6, Silu,
  bf16, float4_e2m1fn_x2, float4_e2m1fn_x2, per_1x32, True, False)`. Large-M keys seen: 32768 and 16384 (E=384), 8192, 4096, ...
  => experts per rank 384 (no mask), inter per rank 1152 (= 2304 / TP2), M per call = local + peer rows <= 32,768.
- Trace (`research/why_half/comm/vllm_traces/dp1_*`): the a4w4 names resolve to the port: `gemm1_a4w4_port_fp4_h5120_i1152_ne384_bm128_cached_sep_xcd2_es2`
  median 864 us (n=320), `gemm2_a4w4_port_hmax8192_imax1152_bm128_...` median 1,117 us (n=320). Gathered M of those steps is
  partial (~16-27k, moe.md 1.2); moe.md's per-layer fit gives ~3.0 ms stage1+2 at M=32,768 [2H].

## 3. SGLang P, same job v3-248: base (a8w4) vs a4w4 (`SGLANG_USE_AITER_MOE_GU_ITLV=0`) [FH]
- Config (`R/s12-v3248b-a4w4-c768f/p0/server.log` server_args): tp_size 4, attn_dp_size 4, ep_size 4, moe_a2a_backend 'none',
  chunked_prefill_size 16384, enable_hierarchical_cache True. Base run same.
- Lookup lines (`p0/server.log`, `[fused_moe] using ...`, 8 occurrences each):
  - a4w4: `flydsl_moe1_afp4_wfp4_bf16_t128x128x256_w2_bnt0_xcd4_fp4 | flydsl_moe2_layout_afp4_wfp4_bf16_t128x128x256_atomic_sbm128 |
    256, 32768, 5120, 2304, 96, 6, Silu, bf16, float4_e2m1fn_x2`; the 16384 tier would be
    `flydsl_moe1_afp4_wfp4_bf16_t64x128x256_w4_bnt0_xcd4_fp4 | ..._t64x256x128_atomic_sbm64`.
  - base: `using 2stage default for ('gfx950', 256, 32768, 5120, 2304, 96, 6, Silu, bf16, float8_e4m3fn` (no tuned a8w4 row at 32768).
- aiter tier rule (`research/aiter_read/out3.txt`, aiter 285579b62 `fused_moe.py:2270-2285`): `_PADDED_M_TIERS = [32768, 131072]`;
  M in 32768..131071 -> 32768. So M = 65,536 uses the 32768 row.
- CSV rows for the E=96 topk 6 a4w4 shape (`out3.txt`, `dsv41_fp4_tuned_fmoe.csv`): 16384 -> 2,469 us (t64x128x256_w4),
  32768 -> 4,632 us (t128x128x256_w2). E=96 a8w4 (`dsv41_fp8_tuned_fmoe.csv`) stops at 16384 (3,114 us). [FH file content; us are
  aiter's recorded tuning numbers, 2H as timings]
- Trace, TP0, 8 x 16,384-token EXTEND steps (`R/<run>/prof_p0/*TP-0*.gz`), ms/step:
  | kernel | base a8w4 | a4w4 |
  |---|---|---|
  | stage 1 full layers (n=20) | 51.82 `mfma_moe1_silu_mul_afp8_wfp4_bf16_t64x128x256_pm1_async_gui_v33`, 2,591 us/call, grid [36,6528] | 119.63 `mfma_moe1_silu_mul_afp4_wfp4_fp4_t128x128x256_pm1_fp4q_sort_async_xcd4_v2out_v33`, 5,982 us/call, grid [18,3456] |
  | stage 2 full layers (n=20) | 34.04 `mfma_moe2_afp8_wfp4_bf16_cshuffle_t64x128x256_..._pm1_abuffer`, 1,702 us | 23.04 `gemm2_a4w4_port_hmax8192_imax2304_bm128_bn128_bk256_atomic_...`, ~1,152 us |
  | activation quant | 13.28 (60 x fp8 `dynamic_per_group_scaled_quant`, input + intermediate) | 3.93 (40 x fp4 quant) |
  | decoder-tail MoE | ~2.9 | ~3.9 |
  | nccl (82/step) | 172.94 | 175.29 |
  | kernel sum | 489.7 | 540.4 |
  Per-rank spread of the a4w4 stage-1 kernel (160 calls per rank): TP0 5,668/5,999/6,167, TP1 5,763/6,057/6,223, TP2 5,563/5,689/6,058,
  TP3 5,761/6,019/6,244 us (min/median/max). Stable per layer and per rank -> not routing imbalance.
- Grid check [2H arithmetic]: grid.y 3456 = 65,536 x 6 / 128 + 384 and 6528 = 65,536 x 6 / 64 + 384, consistent with M = 65,536
  rows, block_m 128 / 64, and the grid sized for all routes (incl. the ~3/4 masked to other ranks).
- Note: stage 2 of the a4w4 path already runs the port family (`gemm2_a4w4_port_..._imax2304_bm128`) under EP4; only stage 1 runs
  the non-port FlyDSL afp4 kernel (moe.md: port stage 1 refuses expert_mask in this aiter).

## 4. Per-FLOP comparison [2H, arithmetic on FH durations]
Stage-1 FLOPs per rank = routes x 2 x 5120 x 2I_rank.
- SGLang EP4: 65,536 x 6 / 4 = 98,304 local routes (uniform routing assumed) x 2 x 5120 x 4608 = 4.64 TFLOP.
  a8w4 2.59 ms -> 1.79 PFLOP/s; a4w4 5.98 ms -> 0.78 PFLOP/s.
- vLLM TP2: at gathered M 21,669 (moe.md 1.2 step), 130,014 routes x 2 x 5120 x 2304 = 3.07 TFLOP in 883-903 us -> ~3.4-3.5 PFLOP/s.
So SGLang's a4w4 stage 1 is ~4.5x below vLLM's port stage 1 per FLOP and ~2.3x below SGLang's own a8w4 stage 1.

## 5. Ranking of the three candidate causes
1. (1) EP strategy / experts per rank: not the cause of a8w4->a4w4 (same EP4 in both runs). Versus vLLM: equal per-rank FLOPs at
   matched load; EP4 forces the masked path, which (a) excludes the port stage-1 kernel and (b) sizes the grid for 4x the local
   routes. Whether (b) costs time: not established.
2. (2) Communication: AG+RS in both engines, nothing like all-to-all in vLLM to port. Comm unchanged a8w4 vs a4w4 (175 vs 173 ms).
   Not ported: route-before-gather (~4-5 ms/step). Comm vs vLLM is a separate gap (COMM.md: floor 130.6 vs 122.0, skew 50.7).
3. (3) Kernel tuning tier / kernel choice: the observed regression is entirely the stage-1 kernel picked by the 32768 tier row
   (tuned at 2x our per-expert rows, without mask). Most likely locus, mechanism not established.

## 6. Measurement that settles it
Op bench in the SGLang image, aiter `fused_moe`, x = 65,536 x 5120 bf16, real or uniform top-6 over 384 with rank-0 expert_mask
(96), SEPARATED a4w4 weights, I = 2304: force each stage-1 candidate (32768 row t128x128x256_w2; 16384 row t64x128x256_w4; a8w4
default) and time per kernel; repeat with the mask removed and M = 16,384 (same local routes, grid 4x smaller) to separate the
masked-grid effect from the kernel itself. Compare to vLLM port at (32,768, I=1152, E=384). moe.md "O1 result" already lists this as
the gate before any further e2e run.

## 7. Cross-references
- `research/why_half/kernels/moe.md` sections 1-3 and "O1 result" (a8w4 92-94 vs a4w4 129-135 ms/step; this file re-derives TP0
  94.3 -> 150.5 ms/step including quant/tail).
- `research/why_half/comm/COMM.md` 1.1-1.3 (SGLang AG/RSv 86.3 + 92.0 ms/step; vLLM AG/RS via naive_dp_ep, MoE-TP2; RSv skew from EP4).
