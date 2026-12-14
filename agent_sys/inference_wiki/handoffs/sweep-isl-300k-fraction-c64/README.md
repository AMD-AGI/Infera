# 300K-ISL fraction sweep at C=64 with the in-process decode bench (GLM-5.2, TP8 / EP1 / DP-attention)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:analysis` `scope:di` `goal:max-tput` `stage:d` `bottleneck:kernel` `method:profiling` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Primary evidence** [Archived record](../../tasks/kernel_profiling/assets/examples/sweep-isl-300k-fraction-c64/README.md)

## Purpose

Question: in a decode batch of fixed size C=64, what does raising the share of very long requests (ISL 300,000) against a 70,000-token background do to the decode-loop TPOT? This is the "mixed long-context batch" question every long-context model meets when its serving mix contains a tail of very long prompts: is a long request a per-request cost (scales with how many there are), or does the batch pay for its longest member regardless?

## Run and environment

- [Recorded environment](../../tasks/kernel_profiling/assets/examples/sweep-isl-300k-fraction-c64/items/env/environment.md)

## Results

- [Recorded result](../../tasks/kernel_profiling/assets/examples/sweep-isl-300k-fraction-c64/items/result/summary.json)

## Reproduction

- [Archived command](../../tasks/kernel_profiling/assets/examples/sweep-isl-300k-fraction-c64/items/command)

## Limitations

## Evidence

- [Primary evidence record](../../tasks/kernel_profiling/assets/examples/sweep-isl-300k-fraction-c64/README.md)
- [Related archive copy 1](../_pd-archive/assets/handbook/handoffs/sweep-isl-300k-fraction-c64/README.md)
