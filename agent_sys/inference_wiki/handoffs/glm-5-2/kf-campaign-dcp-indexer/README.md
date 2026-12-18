# KF campaign: DCP4 split indexer (owned-page logits + local top-2048 + all_gather merge) — 2.39x synthetic, slower in-model

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `arch:dsa` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:dcp` `method:kernel-forge` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic` `main-kernel:dsa-indexer`

**Primary evidence** [Archived record](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-indexer/README.md)

**Producing task** [kf_kernel_optimization](../../../tasks/kf_kernel_optimization/README.md)

## Purpose

Transferability: [agnostic] for the method lessons (real-input validation before e2e; audit optimizer-written selection kernels for capacity caps and fallbacks; live CHECK on a warm-up call is not a real-input check; a layout change re-derives the kernel set); [arch:DSA] [arch:MTP] for the kernel content (sparse-attention indexer with a top-k over a long context, split across context-parallel ranks).

## Run and environment

- [Recorded environment](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-indexer/items/env/environment.md)

## Results

- [Recorded result](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-indexer/items/result/summary.json)

## Reproduction

- [Archived command](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-indexer/items/command)

## Limitations

- [Watch out](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-indexer/items/watchout)

## Evidence

- [Primary evidence record](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-indexer/README.md)
- [Related archive copy 1](../../_pd-archive/assets/handbook/handoffs/kf-campaign-dcp-indexer/README.md)
