# Phase 5 (10-23..10-28): reproduce the 4+4 kit, stack one variable at a time to 48.2k

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/case-llrepro-48k/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 47 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/case-llrepro-48k/items/env/environment.md)

## Results

The source headline reports AgentX total tok/s per GPU (8 GPUs, simulated MTP acceptance): 48,204 (llr37 config, mean of 3 at C104, K3, sim 2.99). Recorded reference: 37,392 (llr1, teammate kit reproduced at C80, K5, sim 3.61). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/case-llrepro-48k/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/case-llrepro-48k/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/case-llrepro-48k/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/case-llrepro-48k/README.md)
