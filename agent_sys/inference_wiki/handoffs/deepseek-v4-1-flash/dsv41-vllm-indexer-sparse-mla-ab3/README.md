# DeepSeek-V4.1 vLLM indexer and sparse MLA overlay A/B3

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `engine:vllm` `hardware:mi355x` `scope:di` `layout:pd-disaggregated` `goal:reduce-tpot` `stage:d` `bottleneck:kernel` `method:kernel-forge` `method:in-process` `main-kernel:sparse-mla` `main-kernel:dsa-indexer`

**Primary evidence** [Selected source projection](content/README.md)

**Producing task** [Related Wiki Task](../../../tasks/kf_kernel_optimization/README.md)

## Purpose

Measure the paired DSA indexer and sparse MLA implementation on real vLLM fixed-batch speculative forwards.

## Run and environment

2026-11-26, MI355X, vLLM DP2 TP1, C448, ISL 173000, OSL 1024, DSpark 5, synthetic acceptance 3.51, seed 1234 and ten warmup iterations. The source built stock and candidate containers; B3 used a fresh compilation cache. Both arms used image `infera-vllm-dsv41:0007cd8087f1-nightly-9c1d45c2`, image id `sha256:57ab3dc0e10f873d117f6c7d581737d3f80c5b6062d25ef38c167163f79d9326` as pinned by the source A/B3 chain, a local build derived from Infera `0007cd8087f1fefd447a3ade75994f6c7d172fe8` on `vllm/vllm-openai-rocm:nightly-9c1d45c21836370104d4eb51d3b46eda20719c47@sha256:694108707f333787b1041caa0e948dd18b86f2450365a94e38819f026275ee32`, which the [shared DSv4.1 vLLM image recipe](../dsv41-original-pd-queue-sweep/content/items/code/README.md) rebuilds; vLLM 0.34.0rc1.dev897+g9c1d45c21 with the base image's `aiter` 0.1.29. The in-process tools use none of the image's Infera additions.

[Recorded environment](content/items/env/environment.md).

## Results

Four interleaved pairs measured native step p50 103.757, 103.692, 103.930 and 103.900 ms, and overlay 102.728, 102.849, 102.668 and 102.208 ms. Mean 103.820→102.613 ms (−1.16%); ranges do not overlap. Every point passed the graph execution and acceptance gates, with 299 target/draft replays per rank and identical realized acceptance 3.514781414. The six mounted module hashes and changed kernel symbols were checked. The independent sparse MLA benchmark measured 1.190–1.356× over validated cases and stock-identical output; the indexer candidate measured 1.244–1.277× on its own gated workset.

[Selected measured data](content/items/result/summary.json).

## Reproduction

Apply the two retained source patches with `patch -p1` to copies of that image's own `aiter` 0.1.29 modules; the stock and patched modules must match the stock and B3 sha256 prefixes in the retained A/B3 record. Mount all six changed modules read-only over their `dist-packages` targets in the same image. Use the [vLLM in-process Tools 2 and 3](../dsv41-inproc-tools-vllm/README.md) with the recorded fixed shape; that kit accepts only image id `sha256:51ceb17d…` by default, so set `PINNED_DIGEST` to the id of the image actually used, as the source A/B3 chain did for `sha256:57ab3dc0…`. Alternate A,B3 and B3,A for four pairs; check each module hash and graph execution count, then compare p50. Profile a separate point for attribution.

## Limitations

The paired measurement times synthetic fixed-input full steps. It establishes no native serving output or end-to-end speedup, and the earlier B2 is a separate session. Unchanged MoE/communication profile groups can vary; attribute only the changed modules. The overall project 2× goal was not reached.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
- [Retained source artifact: source-ab3.md](content/items/result/source-ab3.md)
- [Retained source artifact: ab3-table.txt](content/items/result/ab3-table.txt)
- [Retained source artifact: indexer-4707282.diff](content/items/code/indexer-4707282.diff)
- [Retained source artifact: sparse-mla-aa2a608.diff](content/items/code/sparse-mla-aa2a608.diff)
