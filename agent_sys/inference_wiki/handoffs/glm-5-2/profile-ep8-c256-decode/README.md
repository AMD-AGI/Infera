# Kernel profile: GLM-5.2 decode, TP8 / EP8 / DP-attention, C=256, ISL 70k / OSL 10k (in-process bench)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:profiling` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Archived record](../../../tasks/kernel_profiling/assets/examples/profile-ep8-c256-decode/README.md)

**Producing task** [kernel_profiling](../../../tasks/kernel_profiling/README.md)

## Purpose

What it is: a worked instance of kernel-level decode profiling with the **in-process (scheduler-free) decode bench** (a script that drives SGLang `TpModelWorker` + `EAGLEWorkerV2` directly: no HTTP server, no Scheduler, no PD path; real weights, real MoE routing, real EAGLE draft, synthetic prefix KV, simulated acceptance 3.61). It shows the full loop for one operating point:

## Run and environment

- [Recorded environment](../../../tasks/kernel_profiling/assets/examples/profile-ep8-c256-decode/items/env/environment.md)

## Results

- [Recorded result](../../../tasks/kernel_profiling/assets/examples/profile-ep8-c256-decode/items/result/summary.json)

## Reproduction

- [Archived command](../../../tasks/kernel_profiling/assets/examples/profile-ep8-c256-decode/items/command)

## Limitations

- [Watch out](../../../tasks/kernel_profiling/assets/examples/profile-ep8-c256-decode/items/watchout)

## Evidence

- [Primary evidence record](../../../tasks/kernel_profiling/assets/examples/profile-ep8-c256-decode/README.md)
- [Related archive copy 1](../../_pd-archive/assets/handbook/handoffs/profile-ep8-c256-decode/README.md)
