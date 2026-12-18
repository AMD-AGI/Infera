# E2E profiling on the live PD server: torch/kineto windows, stack sampling, node probes, boundary shims, fault tools, and the verify-graph visibility problem

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:profiling` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Archived record](../../../tasks/kernel_profiling/assets/examples/profile-e2e-live-server/README.md)

**Producing task** [kernel_profiling](../../../tasks/kernel_profiling/README.md)

## Purpose

Transferability: [agnostic] for the layer order, the probes and the traps; [arch:MTP] for the draft/verify/draft_extend graph split; [specific] for the GLM-5.2 numbers (they are priors, not rules).

## Run and environment

- [Recorded environment](../../../tasks/kernel_profiling/assets/examples/profile-e2e-live-server/items/env/environment.md)

## Results

- [Recorded result](../../../tasks/kernel_profiling/assets/examples/profile-e2e-live-server/items/result/summary.json)

## Reproduction

- [Archived command](../../../tasks/kernel_profiling/assets/examples/profile-e2e-live-server/items/command)

## Limitations

- [Watch out](../../../tasks/kernel_profiling/assets/examples/profile-e2e-live-server/items/watchout)

## Evidence

- [Primary evidence record](../../../tasks/kernel_profiling/assets/examples/profile-e2e-live-server/README.md)
- [Related archive copy 1](../../_pd-archive/assets/handbook/handoffs/profile-e2e-live-server/README.md)
