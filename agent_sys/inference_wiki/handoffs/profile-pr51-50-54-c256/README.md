# Kernel profile: TP8 / EP1 / DP-attention / C=256 decode with three candidate kernel PRs (#51, #50, #54) — backend gate, ceiling, deltas

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:analysis` `scope:di` `goal:max-tput` `stage:d` `bottleneck:kernel` `method:profiling` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Primary evidence** [Archived record](../../tasks/kernel_profiling/assets/examples/profile-pr51-50-54-c256/README.md)

## Purpose

An example `kernel_profile`: one day (2026-09-15) of decode-only profiling of GLM-5.2-MXFP4 with the in-process (scheduler-free) decode bench, used to judge three candidate kernel PRs on the team's GLM-5.2 SGLang fork at one operating point (TP8, EP1, DP-attention dp8, C=256, ISL 70000, OSL 10000, simulated acceptance 3.61, EAGLE 5 steps / 6 draft tokens / topk 1, fp8 KV, CUDA graphs ON).

## Run and environment

- [Recorded environment](../../tasks/kernel_profiling/assets/examples/profile-pr51-50-54-c256/items/env/environment.md)

## Results

- [Recorded result](../../tasks/kernel_profiling/assets/examples/profile-pr51-50-54-c256/items/result/summary.json)

## Reproduction

- [Archived command](../../tasks/kernel_profiling/assets/examples/profile-pr51-50-54-c256/items/command)

## Limitations

- [Watch out](../../tasks/kernel_profiling/assets/examples/profile-pr51-50-54-c256/items/watchout)

## Evidence

- [Primary evidence record](../../tasks/kernel_profiling/assets/examples/profile-pr51-50-54-c256/README.md)
- [Related archive copy 1](../_pd-archive/assets/handbook/handoffs/profile-pr51-50-54-c256/README.md)
