# Heterogeneous-ISL batches in the in-process decode bench: feature, F1-F4 findings, verification runs (GLM-5.2)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:analysis` `scope:di` `goal:max-tput` `stage:d` `bottleneck:kernel` `method:profiling` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Primary evidence** [Archived record](../../tasks/kernel_profiling/assets/examples/sweep-heterogeneous-isl-batch/README.md)

## Purpose

Question: can a scheduler-free decode bench run a batch whose requests have **different input lengths (ISLs)** without giving up the determinism gates that make its numbers trustworthy, and what in SGLang has to change for it? Real serving batches are ragged (a 70K-token agentic context next to a 300K one); a bench that only accepts one scalar ISL cannot answer "what does a long-request tail cost the batch".

## Run and environment

- [Recorded environment](../../tasks/kernel_profiling/assets/examples/sweep-heterogeneous-isl-batch/items/env/environment.md)

## Results

- [Recorded result](../../tasks/kernel_profiling/assets/examples/sweep-heterogeneous-isl-batch/items/result/summary.json)

## Reproduction

- [Archived command](../../tasks/kernel_profiling/assets/examples/sweep-heterogeneous-isl-batch/items/command)

## Limitations

## Evidence

- [Primary evidence record](../../tasks/kernel_profiling/assets/examples/sweep-heterogeneous-isl-batch/README.md)
- [Related archive copy 1](../_pd-archive/assets/handbook/handoffs/sweep-heterogeneous-isl-batch/README.md)
