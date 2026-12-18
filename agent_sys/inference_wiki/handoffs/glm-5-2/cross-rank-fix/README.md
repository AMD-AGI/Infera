# Cross-rank transfer failures: dest-local rail, dest-pinned HCA, MC_IB_TIMEOUT=18

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:analysis` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/cross-rank-fix/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 8 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/cross-rank-fix/items/env/environment.md)

## Results

The source headline reports transfer failures / benchmark throughput tok/s (P8D8 aggregate, not per chip): 0 failures, 270,759 tok/s (v3: three patches + MC_IB_TIMEOUT=18). Recorded reference: base image without patches, same node pair and contract: 51 failures, 256,452 tok/s. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/cross-rank-fix/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/cross-rank-fix/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/cross-rank-fix/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/cross-rank-fix/README.md)
