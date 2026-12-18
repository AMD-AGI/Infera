# KF kernels back into SGLang: the sitecustomize overlay, its e2e A/B results, and an overview of the six GLM-5.2 campaigns

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:kernel-forge` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic` `main-kernel:sparse-mla` `main-kernel:dsa-indexer` `main-kernel:routed-moe`

**Primary evidence** [Archived record](../../../tasks/kf_kernel_optimization/assets/examples/kf-overlay-integration/README.md)

**Producing task** [kf_kernel_optimization](../../../tasks/kf_kernel_optimization/README.md)

## Purpose

Applies to: a decode leg (or any serving phase) that is **step-bound** (GPU ~100 % busy inside the forward), where a few model-specific operators dominate the step and you have optimized replacements for them. It does not help when the phase waits on KV transfer, admission, or the router ([decode bottleneck handoff](../decode/README.md), graph node `decode-bound-diagnosis`).

## Run and environment

- [Recorded environment](../../../tasks/kf_kernel_optimization/assets/examples/kf-overlay-integration/items/env/environment.md)

## Results

- [Recorded result](../../../tasks/kf_kernel_optimization/assets/examples/kf-overlay-integration/items/result/summary.json)

## Reproduction

- [Archived command](../../../tasks/kf_kernel_optimization/assets/examples/kf-overlay-integration/items/command)

## Limitations

- [Watch out](../../../tasks/kf_kernel_optimization/assets/examples/kf-overlay-integration/items/watchout)

## Evidence

- [Primary evidence record](../../../tasks/kf_kernel_optimization/assets/examples/kf-overlay-integration/README.md)
- [Related archive copy 1](../../_pd-archive/assets/handbook/handoffs/kf-overlay-integration/README.md)
