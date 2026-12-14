# E2E profiling on the live PD server: torch/kineto windows, stack sampling, node probes, boundary shims, fault tools, and the verify-graph visibility problem

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:analysis` `scope:di` `goal:max-tput` `stage:d` `bottleneck:kernel` `method:profiling` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Primary evidence** [Archived record](../../tasks/kernel_profiling/assets/examples/profile-e2e-live-server/README.md)

## Purpose

Transferability: [agnostic] for the layer order, the probes and the traps; [arch:MTP] for the draft/verify/draft_extend graph split; [specific] for the GLM-5.2 numbers (they are priors, not rules).

## Run and environment

- [Recorded environment](../../tasks/kernel_profiling/assets/examples/profile-e2e-live-server/items/env/environment.md)

## Results

- [Recorded result](../../tasks/kernel_profiling/assets/examples/profile-e2e-live-server/items/result/summary.json)

## Reproduction

- [Archived command](../../tasks/kernel_profiling/assets/examples/profile-e2e-live-server/items/command)

## Limitations

- [Watch out](../../tasks/kernel_profiling/assets/examples/profile-e2e-live-server/items/watchout)

## Evidence

- [Primary evidence record](../../tasks/kernel_profiling/assets/examples/profile-e2e-live-server/README.md)
- [Related archive copy 1](../_pd-archive/assets/handbook/handoffs/profile-e2e-live-server/README.md)
