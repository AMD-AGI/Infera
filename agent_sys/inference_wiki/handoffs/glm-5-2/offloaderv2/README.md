# OffloaderV2: stream MoE expert weights from host to buy prefill KV

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `arch:moe` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/offloaderv2/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 12 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/offloaderv2/items/env/environment.md)

## Results

The source headline reports AgentX tok/s/chip (A2, simulated acceptance 3.61): 25376. Recorded reference: cross-node G4K1 offload g4x1/g4x2 C56 A2 24,362 / 24,896. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/offloaderv2/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/offloaderv2/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/offloaderv2/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/offloaderv2/README.md)
