# Cluster allocation and preemption

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:auxiliary` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/cluster-preemption/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 15 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/cluster-preemption/items/env/environment.md)

## Results

The source headline reports rounds lost to preemption / cancellation (OffloaderV2 burst campaign): 26 of 34 lost; 0 benches on the partition with PreemptExemptTime=1200. Recorded reference: 34 rounds started 2026-10-16..19. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/cluster-preemption/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/cluster-preemption/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/cluster-preemption/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/cluster-preemption/README.md)
