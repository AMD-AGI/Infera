# GLM-5.2 KernelForge integration overview

**Tags** `agent_sys_type:handoff` `kind:handoff` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:kernel-forge` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic` `main-kernel:sparse-mla` `main-kernel:dsa-indexer` `main-kernel:routed-moe` `main_propose:analysis`

**Primary evidence** [Published evidence projection](../../../tasks/kf_kernel_optimization/assets/examples/kf-overlay-integration/README.md)

**Producing task** [kf_kernel_optimization](../../../tasks/kf_kernel_optimization/README.md)

## Purpose

This is the parent of the six GLM-5.2 KernelForge (KF) campaign handoffs. It also gives a side-by-side table of the six campaigns and compares the KF loop as it actually ran with agent_sys example 03 (`03_kernelforge_one_kernel`).

Applies to: a decode leg (or any serving phase) that is **step-bound** (GPU ~100 % busy inside the forward), where a few model-specific operators dominate the step and you have optimized replacements for them. It does not help when the phase waits on KV transfer, admission, or the router (see [bottleneck localization](../bottleneck-localization/README.md)).

Transferability: **[agnostic]** for the integration pattern (import-hook overlay, gates, self-check, fallback, engagement audit, one-variable A/B, catalog record) and the KF-loop lessons; **[arch:DSA] [arch:MLA] [arch:MoE] [arch:MTP]** and gfx950-specific for the kernels and their gates.

The original combined serving comparisons lacked applicable quality evidence. An ungated forward mode faulted the GPU; require engagement and native output checks.

Successful overlay dispatch and validated operator installation procedure. The independent operator packages supply qualified gains.

## Run and environment

- [Recorded environment](../../../tasks/kf_kernel_optimization/assets/examples/kf-overlay-integration/items/env/environment.md)

## Results

- [Selected measured evidence and source scope](../../../tasks/kf_kernel_optimization/assets/examples/kf-overlay-integration/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/kf_kernel_optimization/assets/examples/kf-overlay-integration/items/command)

## Limitations

Successful overlay dispatch and validated operator installation procedure. The independent operator packages supply qualified gains.

## Evidence

- [Source projection](../../../tasks/kf_kernel_optimization/assets/examples/kf-overlay-integration/README.md)
