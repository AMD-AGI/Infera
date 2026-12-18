# SGLANG_PP_COMM_OVERLAP=1 (PP tensor comm on a dedicated stream)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/pp-comm-overlap/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 6 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/pp-comm-overlap/items/env/environment.md)

## Results

The source headline reports AgentX total tok/s per GPU (8 GPUs), mean of 3: 43399. Recorded reference: llr14 config mean 42,689 (3 runs). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/pp-comm-overlap/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/pp-comm-overlap/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/pp-comm-overlap/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/pp-comm-overlap/README.md)
