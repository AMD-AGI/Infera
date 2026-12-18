# DCP decode step levers (custom AR, kv_b BF16 q-rep, split indexer, a2a)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `arch:dsa` `arch:mla` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic` `main-kernel:dsa-indexer` `main-kernel:all-reduce`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/dcp-step-levers/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 17 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/dcp-step-levers/items/env/environment.md)

## Results

The source headline reports decode step ms at running == N (fixed-batch decodebench, sim acceptance 3.61, CUDA graph): split indexer + Triton radix-select merge: 63.3 ms. Recorded reference: replicated DSA decode indexer (kv_b BF16 on in both arms), ~200K cached context, N=32: 72.4-72.5 ms. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/dcp-step-levers/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/dcp-step-levers/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/dcp-step-levers/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/dcp-step-levers/README.md)
