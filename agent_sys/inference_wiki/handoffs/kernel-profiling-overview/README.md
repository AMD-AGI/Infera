# Kernel profiling overview: where to profile (bench vs live), graph-mode attribution via an eager twin, per-phase split, communication share, and what each ROCm profiler can see — decision guide and index

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:analysis` `scope:di` `goal:max-tput` `stage:d` `bottleneck:kernel` `method:profiling` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Primary evidence** [Archived record](../../tasks/kernel_profiling/assets/examples/kernel-profiling-overview/README.md)

## Purpose

Audience: an engineer or an AI agent who must produce, for a NEW model, the ranked kernel/operator table that feeds operator extraction (handoff:workset-glm52-decode), KernelForge campaigns (handoff:kf-campaign-moe-mxfp4 and siblings) and GEMM retune (handoff:gemm-retune-decode).

## Run and environment

- [Recorded environment](../../tasks/kernel_profiling/assets/examples/kernel-profiling-overview/items/env/environment.md)

## Results

- [Recorded result](../../tasks/kernel_profiling/assets/examples/kernel-profiling-overview/items/result/summary.json)

## Reproduction

- [Archived command](../../tasks/kernel_profiling/assets/examples/kernel-profiling-overview/items/command)

## Limitations

- [Watch out](../../tasks/kernel_profiling/assets/examples/kernel-profiling-overview/items/watchout)

## Evidence

- [Primary evidence record](../../tasks/kernel_profiling/assets/examples/kernel-profiling-overview/README.md)
- [Related archive copy 1](../_pd-archive/assets/handbook/handoffs/kernel-profiling-overview/README.md)
