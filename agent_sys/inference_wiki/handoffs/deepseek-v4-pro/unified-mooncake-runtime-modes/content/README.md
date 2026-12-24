# Unified Mooncake runtime registration modes stress test

Recorded historical evidence; no additional experiments were run during publication.

## Result

All three C128 stress scenarios complete 254/256 (two warmup-boundary drops), zero KV-transfer failures: cross-node DMA-BUF off total 2127 tok/s, same-node loopback off 1801 tok/s, cross-node DMA-BUF on capped pool 2277 tok/s. Compiled DMA-BUF path registers without crash at capped KV pool 3.6 GB/card.

[Structured result](items/result/summary.json)

## Environment

Historical July 27 DeepSeek-V4-Pro FP8 on MI355X, SGLang/Infera unified image with bundled Mooncake #2682 and build propagation correction. Test 3 scenarios at C128; cross-node TP8+TP8 and same-node P4D4 RDMA loopback. DMA-BUF choice at runtime.

## Reproduce

Verify that the compiled image contains the original runtime DMA-BUF registration branch, check driver and actual provider registration. Execute three stress scenarios on authorized local/cross-node allocations with the documented capacity cap and effective environment. Confirm transport completion, no transfer errors and smoke. Use original patch/build procedure from its recorded source scope.

## Limitations

Historical functional deployment mode verification, not causal throughput comparison. Test hardware allocation and private site specifics omitted; runtime modes and driver prerequisites must be rechecked.

## Evidence

- [three-mode-stress-results.txt](items/result/source/three-mode-stress-results.txt)
- [s1_c128.json](items/result/source/s1_c128.json)
- [s2_c128.json](items/result/source/s2_c128.json)
- [s3_c128.json](items/result/source/s3_c128.json)
- [Dockerfile.sglang.txt](items/code/Dockerfile.sglang.txt)

[Source manifest](../SOURCE.json)
