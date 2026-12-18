# TP4 / EP4 decode sweep, DP attention off vs on, C = 4..24 (in-process decode bench, GLM-5.2)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:profiling` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Archived record](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-ep4-dpa/README.md)

**Producing task** [kernel_profiling](../../../tasks/kernel_profiling/README.md)

## Purpose

A `decode_bench_sweep` instance: the first topology sweep run with the scheduler-free in-process decode bench (handoff:tool-inprocess-step-bench). Question: on one 4-GPU TP4 / EP4 decode instance, does attention data parallelism (DPA: `--enable-dp-attention`, DP4 / attention-TP1) beat plain attention TP4 (DP1), and where does the preference flip as global concurrency C grows from 4 to 24?

## Run and environment

- [Recorded environment](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-ep4-dpa/items/env/environment.md)

## Results

- [Recorded result](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-ep4-dpa/items/result/summary.json)

## Reproduction

- [Archived command](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-ep4-dpa/items/command)

## Limitations

- [Watch out](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-ep4-dpa/items/watchout)

## Evidence

- [Primary evidence record](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-ep4-dpa/README.md)
- [Related archive copy 1](../../_pd-archive/assets/handbook/handoffs/sweep-tp4-ep4-dpa/README.md)
