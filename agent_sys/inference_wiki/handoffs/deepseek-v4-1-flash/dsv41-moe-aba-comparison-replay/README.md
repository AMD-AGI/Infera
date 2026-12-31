# DeepSeek-V4.1 Flash warmed MoE A/B/A comparison replay

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:aggregated` `main_propose:analysis` `method:ab` `method:experiment-review` `model:deepseek-v4-1-flash` `moe:routed` `scope:aggregated` `stage:p` `workload:random`

**Primary evidence** [Actual source-score arithmetic](content/observations.json)

**Producing task** [AgentX experiment review](../../../tasks/agentx_experiment_review/README.md).

## Purpose

Replay the original qualified #72388 FP4 dispatch and #72385 FP8 combine same-job A/B/A measurements, preserving the same-node control range and the separate correctness evidence.

## Run and environment

The Dec 14, 2026 two-GPU vLLM DP2/TP1 fixed prefill experiments use the original nightly 44d15cc43d, DSpark2, 16,384 input/32 output, 2,048 prompts and concurrency 32. Each A/B/A arm starts a fresh service. The 060 trials followed successful tests on the same allocations; per-arm absolute midpoint timestamps were not retained. Both experiments used native acceptance in aggregated serving. The #72388 arm used corrected #72388 on #71277. Every arm enabled a4w4 on both the target and DSpark draft MoE. None applied #72389.

## Results

| Measured comparison | A1 / B / A2 token/s | Gain versus mean A | Control drift |
| --- | --- | ---: | ---: |
| #72388 MXFP4 dispatch on target and draft | 77,162 / 90,017 / 76,851 | +16.90% | −0.40% |
| #72385 FP8 combine | 76,493 / 80,423 / 76,319 | +5.26% | −0.23% |

The source records native GSM8K (1,319 questions) accuracy 0.961/0.964/0.964 and 0.959/0.963/0.958 for the respective comparisons. The CPU replay recomputes the original bracket means, per-arm range and drift.

## Reproduction

From this Handoff directory, run `python3 -I ../../../utils/compare_measurements.py content/items/comparisons.json` and compare stdout to the retained observations. The [original dispatch record](../dsv41-vllm-mxfp4-target-dispatch/README.md) documents the active flags and independent tests.

## Limitations

The surviving paired reports and code review evidence cover the aggregate experiment. The production target-only stack also applied #72389 to preserve the draft at a8w4. It had no matched 1P1D switch comparison, so the measured +16.90% does not transfer directly. This Handoff is the executed CPU comparison replay of the surviving tables; it establishes the reproducible arithmetic and scoped report output. The result measures the stated prefill component workload, with a separate DI serving comparison needed for an end-to-end claim.

## Evidence

- [Source provenance and exact artifact hashes](SOURCE.json)
- [Original ordered measurement table](content/items/comparisons.json)
- [Replayed comparison observations](content/observations.json)
