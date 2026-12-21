# DeepSeek-V4.1 vLLM indexer and sparse MLA overlay A/B3

## Purpose

Measure the paired DSA indexer and sparse MLA implementation on real vLLM fixed-batch speculative forwards.

## Run and environment

2026-11-26, MI355X, vLLM DP2 TP1, C448, ISL 173000, OSL 1024, DSpark 5, synthetic acceptance 3.51, seed 1234 and ten warmup iterations. The source built stock and candidate containers; B3 used a fresh compilation cache.

## Results

Four interleaved pairs measured native step p50 103.757, 103.692, 103.930 and 103.900 ms, and overlay 102.728, 102.849, 102.668 and 102.208 ms. Mean 103.820→102.613 ms (−1.16%); ranges do not overlap. Every point passed the graph execution and acceptance gates, with 299 target/draft replays per rank and identical realized acceptance 3.514781414. The six mounted module hashes and changed kernel symbols were checked. The independent sparse MLA benchmark measured 1.190–1.356× over validated cases and stock-identical output; the indexer candidate measured 1.244–1.277× on its own gated workset.

[Selected measured data](items/result/summary.json).

## Reproduction

Apply the two retained source patches to the AITER source version used by the original workset. Mount all six changed modules read-only into the same pinned serving image. Use the [vLLM in-process Tools 2 and 3](../../dsv41-inproc-tools-vllm/README.md) with the recorded fixed shape. Alternate A,B3 and B3,A for four pairs; check each module hash and graph execution count, then compare p50. Profile a separate point for attribution.

## Limitations

The paired measurement times synthetic fixed-input full steps. It establishes no native serving output or end-to-end speedup, and the earlier B2 is a separate session. Unchanged MoE/communication profile groups can vary; attribute only the changed modules. The overall project 2× goal was not reached.

[Source and publication manifest](../SOURCE.json).
