# DeepSeek-V4.1 vLLM native FP8 combine collective qualification

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `engine:vllm` `hardware:mi355x` `scope:aggregated` `layout:aggregated` `goal:reduce-tpot` `stage:d` `stage:p` `bottleneck:communication` `method:precision` `main-kernel:reduce-scatter`

**Primary evidence** [Selected source projection](content/README.md)

**Producing task** [Related Wiki Task](../../../tasks/serving-experiment/README.md)

## Purpose

Measure corrected FP8 combine against BF16 summation through the actual communicator, including graph correctness.

## Run and environment

2026-12-15 source #72385, vLLM ROCm nightly 44d15cc43, exact corrected commit 938ddf9691f0f6405e519dbc7a83d3cd0b11f0dd, MI355X, 2 ranks on one node for timing, 2/4 ranks for distributed checks, hidden 5120 BF16 uniform rows, CUDA events over 50 iterations, graph replays ten captured calls.

[Recorded environment](content/items/env/environment.md).

## Results

Corrected #72385 commit 938ddf9691 measured graph BF16→FP8 combine in μs: 119.1→78.5 (512 rows/rank), 336.2→189.5 (1536), 843.4→452.6 (4096), 3379.6→1756.9 (16384). Repeat runs agreed within 2.4%. Eight GPU tests passed on the exact implementation: real CudaCommunicator 2-/4-GPU checks against FP32 sums and BF16 reduce-scatter within the contract bound, graph replay/new inputs bit-identical to eager, disabled and batch-invariant behavior unchanged. Eager small 64-row performance regresses; use a validated cutoff.

[Selected measured data](content/items/result/summary.json).

## Reproduction

Use [vLLM #72385](https://github.com/vllm-project/vllm/pull/72385) exact corrected code and `tests/distributed/test_moe_fp8_combine.py`. Enable `VLLM_MOE_AG_RS_FP8_COMBINE=1` with an applicable token threshold (`VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS`). Compare true communicator outputs to exact FP32 and BF16 reduction bounds, graph replay with new input and matched timing across token counts.

## Limitations

The native AITER custom AG/RS branch retains precedence where eligible, and those specific FULL graph dispatches were not covered by the source test. This is a collective-only positive result. The exact updated PR has no isolated PD P/D switch benefit.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
- [Retained source artifact: source-pr72385.md](content/items/result/source-pr72385.md)
