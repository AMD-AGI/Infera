# TP8 DP-attention decode sweep: EP8 vs EP1 at C=48..320, and its link to the C=256 kernel profiles

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:analysis` `scope:di` `goal:max-tput` `stage:d` `bottleneck:kernel` `method:profiling` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Primary evidence** [Archived record](../../tasks/kernel_profiling/assets/examples/sweep-tp8-ep8-vs-ep1/README.md)

## Purpose

A concurrency sweep with the in-process (scheduler-free) decode bench that answers one layout question for a MoE + DSA/MLA + MTP model on one 8-GPU node: **with TP8 and DP-attention on, does expert parallelism (EP8) or plain TP MoE (EP1) give the lower decode TPOT, and does the answer hold from low to high concurrency?** It also shows how a sweep is tied to a kernel profile at one of its points (C=256), so that a TPOT gap can be followed down to the kernel rows that move.

## Run and environment

- [Recorded environment](../../tasks/kernel_profiling/assets/examples/sweep-tp8-ep8-vs-ep1/items/env/environment.md)

## Results

- [Recorded result](../../tasks/kernel_profiling/assets/examples/sweep-tp8-ep8-vs-ep1/items/result/summary.json)

## Reproduction

- [Archived command](../../tasks/kernel_profiling/assets/examples/sweep-tp8-ep8-vs-ep1/items/command)

## Limitations

- [Watch out](../../tasks/kernel_profiling/assets/examples/sweep-tp8-ep8-vs-ep1/items/watchout)

## Evidence

- [Primary evidence record](../../tasks/kernel_profiling/assets/examples/sweep-tp8-ep8-vs-ep1/README.md)
- [Related archive copy 1](../_pd-archive/assets/handbook/handoffs/sweep-tp8-ep8-vs-ep1/README.md)
