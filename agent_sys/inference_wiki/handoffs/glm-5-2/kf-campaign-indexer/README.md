# KF campaign: DSA indexer logits + top-2048 (gluon paged-MQA logits + sgl-kernel top-k, MTP verify rows)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:kernel-forge` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic` `main-kernel:dsa-indexer`

**Primary evidence** [Archived record](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-indexer/README.md)

**Producing task** [kf_kernel_optimization](../../../tasks/kf_kernel_optimization/README.md)

## Purpose

Transferability: [arch:DSA] [arch:MTP] for the kernel content (paged fp8 MQA logits + exact top-k over long contexts, several verify rows per request sharing one KV history); [agnostic] for gate calibration of selection operators, the dispatch-path check before choosing cases, the engagement check and the approximate-selector hazards.

## Run and environment

- [Recorded environment](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-indexer/items/env/environment.md)

## Results

- [Recorded result](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-indexer/items/result/summary.json)

## Reproduction

- [Archived command](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-indexer/items/command)

## Limitations

- [Watch out](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-indexer/items/watchout)

## Evidence

- [Primary evidence record](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-indexer/README.md)
- [Related archive copy 1](../../_pd-archive/assets/handbook/handoffs/kf-campaign-indexer/README.md)
