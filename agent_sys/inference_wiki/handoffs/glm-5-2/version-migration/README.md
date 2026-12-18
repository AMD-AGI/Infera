# Engine version migration: relax, then step back

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/version-migration/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 11 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/version-migration/items/env/environment.md)

## Results

The source headline reports AgentX total tok/s (per GPU) on the new engine version after the relax-then-step-back method: relaxed e1c 168,389 (21,049/GPU) at C40; full target e2c PASS 164,194 (20,524/GPU) at C44 (no v0.5.19 C44 reference). Recorded reference: v0.5.19 reference 168,260 (21,032/GPU) at C40, index_share ON, other node; phase 1 at full target: 0 of 5 rounds passed. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/version-migration/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/version-migration/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/version-migration/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/version-migration/README.md)
