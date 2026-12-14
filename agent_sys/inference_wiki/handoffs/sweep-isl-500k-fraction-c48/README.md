# 500K-ISL fraction sweep at C=48 (TP8 / EP1 / DP-attention) with the in-process decode bench

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:analysis` `scope:di` `goal:max-tput` `stage:d` `bottleneck:kernel` `method:profiling` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Primary evidence** [Archived record](../../tasks/kernel_profiling/assets/examples/sweep-isl-500k-fraction-c48/README.md)

## Purpose

Transferability: [agnostic] for the design (shuffled order, deterministic gate, exact-grid batch, capacity arithmetic, tenancy/JIT-lock guards, discarded worst-case warm-up); [arch:DSA/MLA+MTP] for the numbers.

## Run and environment

- [Recorded environment](../../tasks/kernel_profiling/assets/examples/sweep-isl-500k-fraction-c48/items/env/environment.md)

## Results

- [Recorded result](../../tasks/kernel_profiling/assets/examples/sweep-isl-500k-fraction-c48/items/result/summary.json)

## Reproduction

- [Archived command](../../tasks/kernel_profiling/assets/examples/sweep-isl-500k-fraction-c48/items/command)

## Limitations

## Evidence

- [Primary evidence record](../../tasks/kernel_profiling/assets/examples/sweep-isl-500k-fraction-c48/README.md)
- [Related archive copy 1](../_pd-archive/assets/handbook/handoffs/sweep-isl-500k-fraction-c48/README.md)
