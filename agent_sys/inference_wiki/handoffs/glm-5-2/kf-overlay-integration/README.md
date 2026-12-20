# GLM-5.2 kernel overlay dispatch and qualification procedure

**Tags** `agent_sys_type:handoff` `kind:handoff` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:kernel-forge` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic` `main-kernel:sparse-mla` `main-kernel:dsa-indexer` `main-kernel:routed-moe` `main_propose:analysis` `main_propose:analysis`

**Primary evidence** [Published evidence projection](../../../tasks/kf_kernel_optimization/assets/examples/kf-overlay-integration/README.md)

**Producing task** [kf_kernel_optimization](../../../tasks/kf_kernel_optimization/README.md)

## Purpose

This is the parent of the six GLM-5.2 KernelForge (KF) campaign handoffs. It also gives a side-by-side table of the six campaigns and compares the KF loop as it actually ran with agent_sys example 03 (`03_kernelforge_one_kernel`).

Applies to: a decode leg (or any serving phase) that is **step-bound** (GPU ~100 % busy inside the forward), where a few model-specific operators dominate the step and you have optimized replacements for them. It does not help when the phase waits on KV transfer, admission, or the router (`pdx:decode`, node decode-bound-diagnosis).

Transferability: **[agnostic]** for the integration pattern (import-hook overlay, gates, self-check, fallback, engagement audit, one-variable A/B, catalog record) and the KF-loop lessons; **[arch:DSA] [arch:MLA] [arch:MoE] [arch:MTP]** and gfx950-specific for the kernels and their gates.

Takeaway for a new model (the numbers are GLM-5.2 priors, simulated MTP acceptance, single runs unless stated): - The overlay was the **largest single decode lever** on GLM-5.2: **+18.9 %** on our PP4 prefill + DPA4 decode stack (ppda1 34,288 -> ppda2 40,780 tok/s/chip, TPOT 20.0 -> 14.2 ms) and **+8.0 %** on a reproduced teammate kit (llr3 37,743 -> llr5 40,777, decode step p50 70.1 -> 55.3 ms). A crossed same-node A/B (2 servers x A1/A2 = 4 benches per arm) gave TPOT mean 14.7-15.3 -> 11.2-11.3 ms (-24 %), p90 -32 %, score +1..+8 %. An ungated mode faulted the GPU.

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
