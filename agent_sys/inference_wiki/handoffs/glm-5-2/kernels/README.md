# Kernels and kernel configs

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:p` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/kernels/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

This is the overview handoff of the kernel branch of the PD-AgentX tuning tree: decode-kernel overlays, the sparse-attention backend choice, GEMM / bmm config tuning, attention micro-kernels, and the two methods that make any of that measurable (kernel attribution under CUDA/HIP graphs, and the A/B protocol for a kernel change). Its children hold the three big items; five smaller items are written inline below (section "Sub-items").

When it applies: after topology, router, memory and speculative-decoding settings are settled and one leg is step-bound, i.e. its GPU is busy inside the forward (for GLM-5.2 at C96: the decode leg, GPU ~100 % busy and KV usage ~0.90; in a separate decode-bench profile the EAGLE TARGET_VERIFY forward was 94.9 % of decode kernel time). Kernel work does not help a leg that waits on KV transfer, admission or the router. The exception is the attention-backend flag, which is a cheap launch-time choice and should be A/B'd early.

Transferability: **[specific tools, agnostic workflow]**. The kernels (a kernel team's generated decode kernels (KF) for GLM-5.2 MXFP4 shapes on gfx950), the aiter csv format, the Triton AMD 2 GiB rule and the DSA backend names are specific to GLM-5.2 / MI355X / ROCm SGLang. The workflow transfers to any model: rank kernels in the deployment's own graph mode, map the live batch-size distribution to kernel shapes, deliver kernels as decode-only runtime overlays or data files, verify engagement per shape and per forward mode, and keep a change only if the decode step p50 of a real run falls.

Correctness-qualified positive experimental effect in its recorded scope.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/kernels/items/env/environment.md)

## Results

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/kernels/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/kernels/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/kernels/README.md)
