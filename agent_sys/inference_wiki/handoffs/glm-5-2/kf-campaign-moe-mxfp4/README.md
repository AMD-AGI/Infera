# KernelForge campaign: GLM-5.2 MXFP4 routed MoE (a4w4, EP1 decode), with the roofline directive

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:kernel-forge` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic` `main-kernel:routed-moe` `main-kernel:mxfp4-gemm`

**Primary evidence** [Archived record](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-moe-mxfp4/README.md)

**Producing task** [kf_kernel_optimization](../../../tasks/kf_kernel_optimization/README.md)

## Purpose

Transferability: method [agnostic]; the byte-roofline reasoning [arch:MoE] (any decode MoE whose weight stream dominates); the numbers are GLM-5.2-MXFP4 / MI355X / one software stack only.

## Run and environment

- [Recorded environment](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-moe-mxfp4/items/env/environment.md)

## Results

- [Recorded result](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-moe-mxfp4/items/result/summary.json)

## Reproduction

- [Archived command](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-moe-mxfp4/items/command)

## Limitations

- [Watch out](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-moe-mxfp4/items/watchout)

## Evidence

- [Primary evidence record](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-moe-mxfp4/README.md)
- [Related archive copy 1](../../_pd-archive/assets/handbook/handoffs/kf-campaign-moe-mxfp4/README.md)
