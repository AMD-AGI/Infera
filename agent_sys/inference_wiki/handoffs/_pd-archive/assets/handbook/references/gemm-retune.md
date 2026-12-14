# GEMM retuning with live shapes

1. Harvest the model's live GEMM sites, mode, shape histogram, dtype, layout and current dispatch. Use rank-local M/N/K, actual padding, and whether the call happens under a graph.
2. Split decode/VERIFY and prefill. Decode often revisits exact or padded small M. Prefill often has a wider range, with full chunks and smaller tails. Weight candidates by measured prevalence.
3. Benchmark incumbent and candidate on the effective backend, same dtype, real strides and graph mode. Check output tolerance and repeat variance. Estimate effect using site time and its occurrence share.
4. Merge or overlay tuned tables without dropping unrelated entries. Log table identity, live hits and fallback. Include any required JIT/prewarm steps.
5. Measure same-stack A/B and re-read live dispatch under the scored load. Re-evaluate after changes to TP/EP, cache behavior or concurrency. Keep near-noise variants as scoped evidence with exact shapes.

Test representations, not just names. Tune for a padded size only if the runtime actually looks up that size. Study expert routing and dense GEMM separately when a collective waits on rank imbalance. A micro win is an upper bound on the direct operator effect before changes to the request loop.

[Kernel method](kernel-profiling-and-optimization.md) · [Tool entrypoints and worked cases](knowledge-map.md)

Detailed GLM-5.2 version with commands, values and incidents: [gemm-retune.md](../handoffs/glm52-case-study/items/references/gemm-retune.md).
