# Muse TP4 mid-run abort `HSA_STATUS_ERROR_OUT_OF_RESOURCES` (4/6 runs on one node): scratch allocation at ~0.2 GB free; `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` runs clean

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:full` `attention:swa` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:aggregated` `model:muse-spark-open` `moe:routed` `scope:aggregated` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/muse-tp4-scratch-crash/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 9 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/muse-tp4-scratch-crash/items/env/environment.md)

## Results

The source headline reports run completion of the InferenceX #4881 TP4 C40 recipe (official 3600 s) and per-GPU total tok/s: o139nr with HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0: completed, 47,995.1, 4,550 req, 3,625 qps samples, 0 crash lines; TP1 free VRAM min 185 MB, below 1,000 MB for ~61 min. Recorded reference: same recipe without the env on the same node: 4 of 6 runs aborted on TP1 (free mem in abort lines 956 / 1062 / 1006 MB); clean control o139r1a 48,011.1. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/muse-tp4-scratch-crash/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/muse-tp4-scratch-crash/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/muse-tp4-scratch-crash/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/muse-tp4-scratch-crash/README.md)
