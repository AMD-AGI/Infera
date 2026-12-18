# JIT caches, graph capture time and warm-up hangs

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/jit-cache-warmup/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 15 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/jit-cache-warmup/items/env/environment.md)

## Results

The source headline reports PD warm-up time after re-seeding a partial / locked aiter JIT cache: 61 s. Recorded reference: >30 min (asyncio.TimeoutError). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/jit-cache-warmup/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/jit-cache-warmup/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/jit-cache-warmup/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/jit-cache-warmup/README.md)
