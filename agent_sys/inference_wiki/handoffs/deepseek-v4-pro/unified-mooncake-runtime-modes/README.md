# Unified Mooncake runtime registration modes stress test

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:kv-transfer` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:auxiliary` `method:rdma` `model:deepseek-v4-pro` `moe:routed` `scope:di` `stage:kv`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Unified Mooncake runtime registration modes stress test.

## Run and environment

Historical July 27 DeepSeek-V4-Pro FP8 on MI355X, SGLang/Infera unified image with bundled Mooncake #2682 and build propagation correction. Test 3 scenarios at C128; cross-node TP8+TP8 and same-node P4D4 RDMA loopback. DMA-BUF choice at runtime.

## Results

All three C128 stress scenarios complete 254/256 (two warmup-boundary drops), zero KV-transfer failures: cross-node DMA-BUF off total 2127 tok/s, same-node loopback off 1801 tok/s, cross-node DMA-BUF on capped pool 2277 tok/s. Compiled DMA-BUF path registers without crash at capped KV pool 3.6 GB/card.

[Structured evidence](content/items/result/summary.json).

## Reproduction

Verify that the compiled image contains the original runtime DMA-BUF registration branch, check driver and actual provider registration. Execute three stress scenarios on authorized local/cross-node allocations with the documented capacity cap and effective environment. Confirm transport completion, no transfer errors and smoke. Use original patch/build procedure from its recorded source scope.

## Limitations

Historical functional deployment mode verification, not causal throughput comparison. Test hardware allocation and private site specifics omitted; runtime modes and driver prerequisites must be rechecked.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/three-mode-stress-results.txt)
- [Source artifact 2](content/items/result/source/s1_c128.json)
- [Source artifact 3](content/items/result/source/s2_c128.json)
- [Source artifact 4](content/items/result/source/s3_c128.json)
- [Source artifact 5](content/items/code/Dockerfile.sglang.txt)
