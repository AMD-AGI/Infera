# Step D: cross-check of the shape-A decode hot ops -> agreed top-4 + shapes + workset spec (2026-11-25)

Plan A-E (mission.md, user 14:40Z). Deployment: llying repro pd1p1d-c640-r4-a4w4p (489,954), decode leg vLLM DP2 TP1,
DSpark 5 synthetic 3.51, fp8 KV, mxfp4 indexer, aiter MoE; image infera-vllm-dsv41 (vllm 0.34.0rc1.dev897+g9c1d45c21).

## 1. Sources (all first-hand)
| id | what | batch / context | where |
|---|---|---|---|
| E2E | llying repro decode torch-profiler trace (trace-d), 35 steps, both DP ranks, real PD serving | AgentX c640, live | `../llying_repro_steplog_20261124/e2e_trace/trace-d/` |
| T3 | vLLM tool 3 (whole-step DSpark bench) profile, graph on, steps 20-25, both ranks | 224 req/rank x 6 tok, ISL 173k | `inproc_bench_20261125/vllm_inproc/tool3_spec_step/results_20261125/profile_shapeA/` |
| T2 | vLLM tool 2 (per-op micro-bench, standalone graph replay, cold weights, seeded balanced routing) + shape export | 223 req/rank x 6 tok, ISL 173k | `tool2_shapeA/shapeA_u173k_c446_r2/` (also list-ISL run `shapeA_list_c448_r2`) |
| kf | kf calibrated-profiler decode table (colocated proxy, 30-64 req/rank) | lower batch | `dsv41_kf_20261120/results/kfp-b-decode-rollup.md` |

Step time agreement (validates T3 as a stand-in for the deployment): T3 step p50 104.30 ms; real `vllm serve` same shape
104.27 ms; llying steady step p50 101.5 ms. T2 forward (verify + draft) 96.56 ms, roll-up ratio 0.935.

## 2. Kernel-family share of the critical (main) stream, per step
Method: `scripts/family_share.py` (E2E, T3), T2 per-op rows (`scripts/rank_rows.py`); main stream = the stream with most
kernels; side streams add only 27.5 ms over 35 steps in E2E (all-stream busy 3127 ms vs main 3100 ms).

| family (kernels) | E2E r0/r1 % main (ms/step) | T3 r0/r1 % main (ms/step) | T2 ms/step (share of roll-up) | agree? |
|---|---|---|---|---|
| NCCL (MoE DP dispatch all-gather + combine reduce-scatter) | 24.2/24.1 (21.4) | 24.6/24.8 (25.1) | 23.2 (25.7%) | yes - not a kernel target |
| MoE stage 1 `mfma_moe1_silu_mul_afp8_wfp4` | 21.3/21.5 (18.9) | 20.8/20.9 (21.3) | 18.2 | yes |
| mxfp8 block-32 dense GEMM (`bmm_a8w8_mxscale*` + `flydsl_mxpsh*` + `flydsl_bpreshuffle_mxfp8*`) | 8.2+3.9 = 12.1 (10.7) | 6.2+6.1 = 12.3 (12.6) | ~10.7 (wq_b 2.7, wo_b 2.6, wo_a 2.0, wqkv_a 0.9, shared experts ~2.5) | yes (split between backends differs) |
| MoE stage 2 `gemm2_a4w4` | 12.1/12.0 (10.7) | 12.0/11.9 (12.2) | 10.1 | yes |
| indexer top-k (`_pa_mqa_logits_mxfp4` + `radix_topk`) | 5.0/5.1 (4.5) | 4.7/4.8 (4.8) | 4.7 (5.2%) | yes |
| mHC (`mega_mhc`, mhc_post/pre) | 4.6 (4.0) | 4.2 (4.3) | 3.9 (4.3%) | yes - already optimised (kf rounds 1-4) |
| sparse MLA `_sparse_mla_fp8` | 4.1 (3.6) | 4.3 (4.4) | 4.3 (4.8%) | yes |
| engram lookup (main-stream part; 2 launches/step, 1 on main) | 5.1 (4.5) | 6.0 (6.2) | 0.47 (0.233 ms/call isolated) | NO (see 4) |
| MoE misc (top-k gating, sorting, mx quant) | 2.5 | 2.3 | ~1.6 | yes |

## 3. Agreed top-4 (kernel-optimisation targets; NCCL and the already-forged mHC excluded)
| # | operator | share of decode step (E2E / T3 / T2) | entry point |
|---|---|---|---|
| 1 | MoE stage 1: fused gate/up + SiLU, fp8(mx) act x fp4 weights | 21.3 / 20.8 / ~20 % | `vllm._aiter_ops.rocm_aiter_ops.fused_moe` -> aiter fused_moe (FlyDSL `mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x128x256`) |
| 2 | mxfp8 block-32 dense GEMMs (attention projections, shared experts, wo_a BMM) | 12.1 / 12.3 / ~11.8 % | `vllm::rocm_mxfp8_block32_gemm(_quant)`, `vllm::rocm_dsv41_mxfp8_wo_a_bmm` |
| 3 | MoE stage 2: down projection a4w4 | 12.1 / 12.0 / ~11 % | aiter fused_moe stage 2 (`gemm2_a4w4_port_..._bm64_bn256_bk128`) |
| 4 | Indexer top-k: paged mxfp4 MQA logits + radix top-k | 5.0 / 4.7 / 5.2 % | `RocmSparseAttnIndexer` / `RocmSparseMQAIndexer` -> `_pa_mqa_logits_mxfp4_kernel`, `radix_topk_one_block_decode_mixed_k512/k2048` |
| reserve | sparse MLA fp8 decode | 4.1 / 4.3 / 4.8 % | `rocm_aiter_ops.triton_sparse_mla_fwd` |

Top-4 combined: ~50% of the critical-path step (E2E 50.5%, T3 49.8%).

## 4. Disagreements (recorded, not resolved)
- **Engram lookup**: in place it costs 4.5 ms (E2E) / 6.2 ms (T3) per main-stream launch, isolated (T2) 0.233 ms per call -
  a ~20x gap. T2 runs the lookup inline with its side stream detached (needed for standalone capture). What makes the in-place
  launch slow (contention with concurrent streams, host-resident table traffic, other) is not measured. Excluded from the
  top-4 because an isolated-kernel campaign would start from 0.23 ms; measurement that would decide it: the lookup alone on the
  serving step with the other streams idle (or nsys/rocprof counters of the in-place launch).
- **mxfp8 GEMM backend split**: E2E sends fewer calls to `flydsl_bpreshuffle_mxfp8` (360 vs 1400 in 35 steps) and more to
  `bmm_a8w8_mxscale`/hipBLASLt than T2/T3 at shape A; the family total agrees. Cause not measured (dispatch by M at a
  different instantaneous batch is a candidate, unverified).
- T2 roll-up/forward ratio 0.935 (6.2 ms not covered by rows).

## 5. Shape distribution (per decode rank, steady window; `../llying_repro_steplog_20261124/decode_shape_summary.json`)
- T = query tokens per step = running reqs x 6: p10 1128, p25 1260, **p50 1368**, mean 1340, p75 1452, p90 1530, p99 1626, max 1692.
  Bench point T = 1338 (223 x 6).
- Context per request: p10 155k, p50 173k, p90 192k, p99 211k; max context in batch p50 ~830k (list ISL preset).
- MoE: after the naive DP dispatch, M into experts = 2T (DP2); E=384, top-k 6, hidden 5120, intermediate 2304/2 per rank
  (experts TP-sharded over DP2: w13 [384,2304,2560] fp4x2, w2 [384,5120,576] fp4x2). Draft (DSpark) MoE: 128 experts, top-k 3, M = 2 x 1115.
- mxfp8 GEMMs (M = T): wq_b N=32768 K=1280 (40/step); wo_b N=5120 K=8192 (40); wqkv_a N=1792 K=5120 (39+4);
  wo_a BMM a [T,32768] fp8 x w [8192,4096] fp8 (40); N=4096 K=1280 (8/step, indexer layers); N=25600 K=6144 (2/step; module not identified);
  shared experts (flydsl_mxpsh 96x256 / 128x128 tiles) K=5120 - exact N per call in the call records.
- Indexer: 32 index heads x 128, mxfp4, top-k 512 (2048 on the candidate-source layer 20), compress ratio 2 (c2 layers) / 1 (c1).
- Sparse MLA: q [T,64,512] fp8, KV pool [626271,32,512] fp8, top-k index list 171264 (T x 128).
- Call records with every shape: `tool2_shapeA/*/aklr_export/rank*/calls.*.jsonl`, `operator_shapes.*.json`.

## 6. Workset
`workset_spec.yaml` (this dir): the four operators in the kf workset schema (dsv41flash.mhc-seam layout), with observed shape
cases, provenance shares, entry points and edit targets. Harness files (definitions/workloads/correctness/performance
runners, forge task) are listed as `missing_fields`: to be generated by kf with its `workset/build/make_workset.py`
pattern (step E), then validated on GPU before Forge.
