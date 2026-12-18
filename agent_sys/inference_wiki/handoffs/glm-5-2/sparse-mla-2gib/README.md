# Triton sparse MLA slow path when the KV pool tensor > 2 GiB

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `arch:dsa` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:p` `workload:agentic` `main-kernel:sparse-mla`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/sparse-mla-2gib/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 11 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/sparse-mla-2gib/items/env/environment.md)

## Results

The source headline reports sparse MLA prefill kernel time per call (ms), one layer: 5.119 ms with the production 6.2 GB pool (5.120 ms at 2.3 GB). Recorded reference: 3.710 ms with a 0.3 GB pool (3.711 ms at 1.9 GB). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/sparse-mla-2gib/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/sparse-mla-2gib/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/sparse-mla-2gib/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/sparse-mla-2gib/README.md)
