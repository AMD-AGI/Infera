# DeepSeek-V4.1 vLLM HIP VMM host memory functional regression

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:auxiliary` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `engine:vllm` `hardware:mi355x` `scope:aggregated` `layout:aggregated` `goal:max-tput` `stage:all` `bottleneck:runtime` `method:allocator`

**Primary evidence** [Selected source projection](content/README.md)

**Producing task** [Related Wiki Task](../../../tasks/tooling-preflight/README.md)

## Purpose

Verify working ROCm host VMM allocation and UVA access for the tested runtime, including fallback behavior.

## Run and environment

2026-12-15 source vLLM #72384, MI355X, earlier c508ebb609 and later branch on nightly 44d15cc43 with updated files; source tests run on 2 and 4 GPUs.

[Recorded environment](content/items/env/environment.md).

## Results

The updated #72384 source tests preserved actual UVA/Engram functionality: 3 HIP-VMM-specific cases passed, including shared host memory and allocation fallback; 37 tests of Engram DP sharding passed on four GPUs. The later combined run measured 72 pass, 4 skip and one staged-write failure that also occurs in the base image and passes alone. The source specifies pointer validity across CPU/GPU writes and unmap on cleanup. These are native functional checks; no isolated PD eviction or throughput benefit was measured for this exact latest PR implementation.

[Selected measured data](content/items/result/summary.json).

## Reproduction

Use [vLLM #72384](https://github.com/vllm-project/vllm/pull/72384) and its recorded `tests/kernels/core/test_uva.py` and `tests/distributed/test_engram_dp_shard.py` test commands on the compatible runtime. Verify CPU/GPU visibility, unmapping, fallback, and actual process eviction statistics separately.

## Limitations

The exact latest PR eviction/throughput effect is not isolated. The combined suite has a known staged-write failure on the base and candidate; retain the narrower passing test scope and do not claim all tests passed.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
- [Retained source artifact: source-pr72384.md](content/items/result/source-pr72384.md)
