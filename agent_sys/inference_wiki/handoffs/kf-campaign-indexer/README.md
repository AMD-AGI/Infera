# KF campaign: DSA indexer logits + top-2048 (gluon paged-MQA logits + sgl-kernel top-k, MTP verify rows)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:kernel-forge` `scope:di` `goal:max-tput` `stage:d` `bottleneck:kernel` `method:kernel-forge` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Primary evidence** [Archived record](../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-indexer/README.md)

## Purpose

Transferability: [arch:DSA] [arch:MTP] for the kernel content (paged fp8 MQA logits + exact top-k over long contexts, several verify rows per request sharing one KV history); [agnostic] for gate calibration of selection operators, the dispatch-path check before choosing cases, the engagement check and the approximate-selector hazards.

## Run and environment

- [Recorded environment](../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-indexer/items/env/environment.md)

## Results

- [Recorded result](../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-indexer/items/result/summary.json)

## Reproduction

- [Archived command](../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-indexer/items/command)

## Limitations

- [Watch out](../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-indexer/items/watchout)

## Evidence

- [Primary evidence record](../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-indexer/README.md)
- [Related archive copy 1](../_pd-archive/assets/handbook/handoffs/kf-campaign-indexer/README.md)
