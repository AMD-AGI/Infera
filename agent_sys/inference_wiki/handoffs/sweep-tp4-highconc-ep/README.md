# TP4 / DP-attention high-concurrency decode sweep: EP off (ep1) vs EP on (ep4), C = 64 / 96 / 128 (+ C >= 160 infeasibility)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:analysis` `scope:di` `goal:max-tput` `stage:d` `bottleneck:kernel` `method:profiling` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Primary evidence** [Archived record](../../tasks/kernel_profiling/assets/examples/sweep-tp4-highconc-ep/README.md)

## Purpose

Transferability: [arch:MoE] [arch:MTP] for the EP question; [agnostic] for the method (same-node single-variable pairs, deterministic validity gate, pool-size model, measured infeasibility).

## Run and environment

- [Recorded environment](../../tasks/kernel_profiling/assets/examples/sweep-tp4-highconc-ep/items/env/environment.md)

## Results

- [Recorded result](../../tasks/kernel_profiling/assets/examples/sweep-tp4-highconc-ep/items/result/summary.json)

## Reproduction

- [Archived command](../../tasks/kernel_profiling/assets/examples/sweep-tp4-highconc-ep/items/command)

## Limitations

## Evidence

- [Primary evidence record](../../tasks/kernel_profiling/assets/examples/sweep-tp4-highconc-ep/README.md)
- [Related archive copy 1](../_pd-archive/assets/handbook/handoffs/sweep-tp4-highconc-ep/README.md)
