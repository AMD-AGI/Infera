# Decode GEMM retune from live-log fallbacks (aiter BF16 a16w16): csv #1 75 shapes +0.9 %, csv #2 49 FP8-draft shapes neutral

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:kernel-forge` `scope:di` `goal:max-tput` `stage:d` `bottleneck:kernel` `method:gemm-tuning` `method:exact-m` `evidence:historical` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Primary evidence** [Archived record](../../tasks/gemm_retune/assets/examples/gemm-retune-decode/README.md)

## Purpose

An example of the `gemm_tuned_configs` handoff (task package `gemm_retune`): the complete decode-side GEMM retune done on GLM-5.2, written as a recipe for a new model. It covers the procedure (harvest -> tune -> check -> mount -> verify -> A/B), the two tuned csvs and what the tuner chose, the e2e A/B, a code read of how aiter merges and looks up tuned rows, and the traps.

## Run and environment

- [Recorded environment](../../tasks/gemm_retune/assets/examples/gemm-retune-decode/items/env/environment.md)

## Results

- [Recorded result](../../tasks/gemm_retune/assets/examples/gemm-retune-decode/items/result/summary.json)

## Reproduction

- [Archived command](../../tasks/gemm_retune/assets/examples/gemm-retune-decode/items/command)

## Limitations

- [Watch out](../../tasks/gemm_retune/assets/examples/gemm-retune-decode/items/watchout)

## Evidence

- [Primary evidence record](../../tasks/gemm_retune/assets/examples/gemm-retune-decode/README.md)
- [Related archive copy 1](../_pd-archive/assets/handbook/handoffs/gemm-retune-decode/README.md)
