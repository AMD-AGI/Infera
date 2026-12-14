# KF campaign: DCP4 split indexer (owned-page logits + local top-2048 + all_gather merge) — 2.39x synthetic, slower in-model

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:kernel-forge` `scope:di` `goal:max-tput` `stage:d` `bottleneck:kernel` `method:kernel-forge` `method:dcp` `arch:dsa` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Primary evidence** [Archived record](../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-indexer/README.md)

## Purpose

Transferability: [agnostic] for the method lessons (real-input validation before e2e; audit optimizer-written selection kernels for capacity caps and fallbacks; live CHECK on a warm-up call is not a real-input check; a layout change re-derives the kernel set); [arch:DSA] [arch:MTP] for the kernel content (sparse-attention indexer with a top-k over a long context, split across context-parallel ranks).

## Run and environment

- [Recorded environment](../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-indexer/items/env/environment.md)

## Results

- [Recorded result](../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-indexer/items/result/summary.json)

## Reproduction

- [Archived command](../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-indexer/items/command)

## Limitations

- [Watch out](../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-indexer/items/watchout)

## Evidence

- [Primary evidence record](../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-indexer/README.md)
- [Related archive copy 1](../_pd-archive/assets/handbook/handoffs/kf-campaign-dcp-indexer/README.md)
