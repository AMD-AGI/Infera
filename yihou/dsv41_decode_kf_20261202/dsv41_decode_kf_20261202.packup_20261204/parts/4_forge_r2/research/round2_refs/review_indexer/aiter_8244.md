## Summary
- Add an optional in-kernel head-weight projection to Triton `q_rope_mxfp4_quant`.
- Pass `hidden` `[T, K]` and head-major `weights_proj` `[H, K]` and the kernel computes `hidden @ weights_proj.T` in fp32, rounds through bf16, and stores the scaled weights next to the MXFP4 query.
- Mutually exclusive with the existing pre-projected `weights` argument. Callers that omit both new tensors are unchanged.
- `proj_block_k` (the K tile) is validated as a positive power of two that divides the hidden width `K`, since the kernel tiles with `tl.arange(0, BLOCK_K)` (addresses Copilot's review on ROCm/aiter#8244).
- ATOM uses this to drop the per-layer indexer `weights_proj` GEMM on gfx1250 FP4 NATURAL steps of at most 128 rows.

## Motivation
On gfx1250 decode, indexer `weights_proj` is a small bf16 GEMM (32 heads by hidden 5120) that still costs its own launch. vLLM #67368 folds that projection into the MXFP4 query-quant kernel. This op already does GPT-J RoPE plus MXFP4 quant and already emits NATURAL e8m0 scales, which is the gfx1250 FP4 query layout, so the projection fits in the same launch.

## Test plan
- [x] `python3 -m py_compile` on the wrapper and the kernel
- [x] `git apply --check` on current aiter main and on the 20261118 image tree
- [x] Single-GPU kernel microbenchmark of the fused launch against quant plus a separate bf16 GEMM
- [x] C32 endpoint, 10-minute issue window, baseline vs ATOM wired to this op, on `rocm/mlperf-inference:gfx1250-atom-dsv41-pd-20261118` with `run_ep.sh dep`
- [ ] CI on this PR

## Result
Kernel microbenchmark, 1x gfx1250, indexer shapes (32 heads, head dim 128, hidden 5120), 300 iterations. Fused is one `q_rope_mxfp4_quant` launch. Unfused is that quant launch plus a separate bf16 `weights_proj` GEMM. `q_fp4` and `q_scale` were byte-identical at every row count.

| rows | fused (µs) | unfused (µs) | speedup | weights max abs err |
|---:|---:|---:|---:|---:|
| 6 | 22.71 | 28.13 | 1.24× | 0 |
| 32 | 23.02 | 27.94 | 1.21× | 0 |
| 64 | 22.90 | 27.95 | 1.22× | 0 |
| 128 | 23.08 | 28.05 | 1.22× | 2.98e-8 |

C32 endpoint, 10-minute issue window, same image and recipe, with the ATOM caller. tok/s/GPU is client TPS / 4. Inline accuracy threshold is 52.36%.

| | tok/s/GPU | inline accuracy | TPOT median |
|---|---:|---:|---:|
| baseline | 1727.9 | 53.70% | 1.84 ms |
| patch | 1777.1 | 53.33% | 1.87 ms |

The patch is +49.2 tok/s/GPU (+2.85%) and stays above the accuracy threshold.

## Unit test
No new in-repo pytest. The kernel microbenchmark is the unit check that was run: for each row count, fused `q_fp4` and `q_scale` matched the unfused quant byte for byte, and the projected weights matched a separate bf16 GEMM (max abs error 0 at 6, 32, and 64 rows; 2.98e-8 at 128 rows against the fp32 reference).

