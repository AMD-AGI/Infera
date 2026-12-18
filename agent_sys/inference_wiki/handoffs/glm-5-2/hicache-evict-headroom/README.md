# Eviction headroom (E1) and the write-back fence

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/hicache-evict-headroom/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 8 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/hicache-evict-headroom/items/env/environment.md)

## Results

The source headline reports AgentX score tok/s/GPU: 49,807 / 49,631 (2 runs, mean 49,719). Recorded reference: llr37-v3 base 48,360 (4+4, PP4 prefill, HiCache write_back 250 GB/rank). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/hicache-evict-headroom/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/hicache-evict-headroom/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/hicache-evict-headroom/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/hicache-evict-headroom/README.md)
