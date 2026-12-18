# Case: index_share decode memory access fault

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `arch:dsa` `arch:mtp` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/index-share-maf/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 14 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/index-share-maf/items/env/environment.md)

## Results

The source headline reports decode Memory access fault count over full AgentX A1+A2: 0 MAF in idxf1a/b/c (3 nodes) + dbge6a A1 with the fix. Recorded reference: 8 faulting rounds without the fix (index_share true). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/index-share-maf/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/index-share-maf/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/index-share-maf/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/index-share-maf/README.md)
