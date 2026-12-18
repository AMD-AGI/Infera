# KF kernels back into SGLang: the sitecustomize overlay, its e2e A/B results, and an overview of the six GLM-5.2 campaigns

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e` `scope:di` `goal:max-tput` `stage:d` `bottleneck:kernel` `method:kernel-forge` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Primary evidence** [Archived record](../../tasks/kf_kernel_optimization/assets/examples/kf-overlay-integration/README.md)

## Purpose

Applies to: a decode leg (or any serving phase) that is **step-bound** (GPU ~100 % busy inside the forward), where a few model-specific operators dominate the step and you have optimized replacements for them. It does not help when the phase waits on KV transfer, admission, or the router ([decode bottleneck handoff](../decode/README.md), graph node `decode-bound-diagnosis`).

## Run and environment

- [Recorded environment](../../tasks/kf_kernel_optimization/assets/examples/kf-overlay-integration/items/env/environment.md)

## Results

- [Recorded result](../../tasks/kf_kernel_optimization/assets/examples/kf-overlay-integration/items/result/summary.json)

## Reproduction

- [Archived command](../../tasks/kf_kernel_optimization/assets/examples/kf-overlay-integration/items/command)

## Limitations

- [Watch out](../../tasks/kf_kernel_optimization/assets/examples/kf-overlay-integration/items/watchout)

## Evidence

- [Primary evidence record](../../tasks/kf_kernel_optimization/assets/examples/kf-overlay-integration/README.md)
- [Related archive copy 1](../_pd-archive/assets/handbook/handoffs/kf-overlay-integration/README.md)
