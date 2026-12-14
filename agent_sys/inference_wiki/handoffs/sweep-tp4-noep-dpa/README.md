# TP4 / EP1 (no expert parallel) / DP-attention decode sweep, C=4..48, with a same-node EP4 control (GLM-5.2, in-process bench)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:analysis` `scope:di` `goal:max-tput` `stage:d` `bottleneck:kernel` `method:profiling` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Primary evidence** [Archived record](../../tasks/kernel_profiling/assets/examples/sweep-tp4-noep-dpa/README.md)

## Purpose

Questions it answers: 1. What is the decode operating curve (TPOT and tok/s vs C) at TP4 + DPA with EP off? 2. Is EP off faster than EP4 at small per-rank batches, and how does the gap move with C? 3. Does EP1 + DPA need any code change in the bench? (No: it ran on the first attempt.)

## Run and environment

- [Recorded environment](../../tasks/kernel_profiling/assets/examples/sweep-tp4-noep-dpa/items/env/environment.md)

## Results

- [Recorded result](../../tasks/kernel_profiling/assets/examples/sweep-tp4-noep-dpa/items/result/summary.json)

## Reproduction

- [Archived command](../../tasks/kernel_profiling/assets/examples/sweep-tp4-noep-dpa/items/command)

## Limitations

- [Watch out](../../tasks/kernel_profiling/assets/examples/sweep-tp4-noep-dpa/items/watchout)

## Evidence

- [Primary evidence record](../../tasks/kernel_profiling/assets/examples/sweep-tp4-noep-dpa/README.md)
- [Related archive copy 1](../_pd-archive/assets/handbook/handoffs/sweep-tp4-noep-dpa/README.md)
