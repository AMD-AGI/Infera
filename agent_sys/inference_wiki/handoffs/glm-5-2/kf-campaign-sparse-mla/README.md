# KF campaign: decode sparse MLA (Triton `triton_sparse_mla_fwd`, 64-head fp8, MTP verify rows)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:kernel-forge` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic` `main-kernel:sparse-mla`

**Primary evidence** [Archived record](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-sparse-mla/README.md)

**Producing task** [kf_kernel_optimization](../../../tasks/kf_kernel_optimization/README.md)

## Purpose

Transferability: [arch:MLA] [arch:DSA] [arch:MTP] for the kernel content (any sparse/top-k MLA decode with all heads on a rank and many short query rows); [agnostic] for the campaign method, the verification ladder and the traps.

## Run and environment

- [Recorded environment](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-sparse-mla/items/env/environment.md)

## Results

- [Recorded result](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-sparse-mla/items/result/summary.json)

## Reproduction

- [Archived command](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-sparse-mla/items/command)

## Limitations

## Evidence

- [Primary evidence record](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-sparse-mla/README.md)
- [Related archive copy 1](../../_pd-archive/assets/handbook/handoffs/kf-campaign-sparse-mla/README.md)
