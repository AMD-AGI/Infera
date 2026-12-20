# DeepSeek-V4.1 Flash warmed MoE A/B/A comparison replay

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `scope:di` `goal:max-tput` `model:deepseek-v4-1-flash` `attention:swa` `attention:csa2` `moe:routed` `engine:vllm` `hardware:mi355x` `stage:p` `method:ab` `method:comparison-review` `evidence:historical`

**Primary evidence** [Actual source-score arithmetic](content/observations.json)

**Producing task** [AgentX experiment review](../../../tasks/agentx_experiment_review/README.md).

## Purpose

Replay the original qualified #72388 FP4 dispatch and #72385 FP8 combine same-job A/B/A measurements, preserving the same-node control range and the separate correctness evidence.

## Run and environment

The Dec 14, 2026 two-GPU vLLM DP2/TP1 fixed prefill experiments use the original nightly 44d15cc43d, DSpark2, 16,384 input/32 output, 2,048 prompts and concurrency 32. Each A/B/A arm starts a fresh service. The 060 trials followed successful tests on the same allocations; per-arm absolute midpoint timestamps were not retained.

## Results

| Measured comparison | A1 / B / A2 token/s | Gain versus mean A | Control drift |
| --- | --- | ---: | ---: |
| #72388 MXFP4 dispatch | 77,162 / 90,017 / 76,851 | +16.90% | −0.40% |
| #72385 FP8 combine | 76,493 / 80,423 / 76,319 | +5.26% | −0.23% |

The source records native GSM8K (1,319 questions) accuracy 0.961/0.964/0.964 and 0.959/0.963/0.958 for the respective comparisons. The CPU replay recomputes the original bracket means, per-arm range and drift.

## Reproduction

From the Handoff directory run `python3 -I ../../../utils/compare_measurements.py content/comparisons.json --json content/observations.json`.

## Limitations

Both original single-engine positive measurements have surviving paired reports and code review evidence, while their complete original deployment/run directories remain unavailable. Their optimization experiences carry the missing-Handoff tag. This Handoff is the executed CPU comparison replay of the surviving tables; it establishes the reproducible arithmetic and scoped report output. The result measures the stated prefill component workload, with a separate DI serving comparison needed for an end-to-end claim.

## Evidence

- [Source provenance and exact artifact hashes](SOURCE.json)
- [Original ordered measurement table](content/comparisons.json)
- [Replayed comparison observations](content/observations.json)
