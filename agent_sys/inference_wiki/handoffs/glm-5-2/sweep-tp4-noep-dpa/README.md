# TP4 / EP1 (no expert parallel) / DP-attention decode sweep, C=4..48, with a same-node EP4 control (GLM-5.2, in-process bench)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:profiling` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Archived record](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-noep-dpa/README.md)

**Producing task** [kernel_profiling](../../../tasks/kernel_profiling/README.md)

## Purpose

Questions it answers: 1. What is the decode operating curve (TPOT and tok/s vs C) at TP4 + DPA with EP off? 2. Is EP off faster than EP4 at small per-rank batches, and how does the gap move with C? 3. Does EP1 + DPA need any code change in the bench? (No: it ran on the first attempt.)

## Run and environment

- [Recorded environment](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-noep-dpa/items/env/environment.md)

## Results

- [Recorded result](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-noep-dpa/items/result/summary.json)

## Reproduction

- [Archived command](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-noep-dpa/items/command)

## Limitations

- [Watch out](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-noep-dpa/items/watchout)

## Evidence

- [Primary evidence record](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-noep-dpa/README.md)
- [Related archive copy 1](../../_pd-archive/assets/handbook/handoffs/sweep-tp4-noep-dpa/README.md)
