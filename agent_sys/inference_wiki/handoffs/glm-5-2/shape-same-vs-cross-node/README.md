# Same-node vs cross-node legs: the KV path decides

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/shape-same-vs-cross-node/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/shape-same-vs-cross-node/items/env/environment.md)

## Results

The source headline reports AgentX tok/s/chip (A2, 3600 s, simulated acceptance 3.61): cross-node 24,362 / 24,896 (g4x1 / g4x2); 25,376 with OffloaderV2 G3 (g3x1). Recorded reference: same-node 1P1D P4D4 C56, mean of 3 nodes = 21,289. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/shape-same-vs-cross-node/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/shape-same-vs-cross-node/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/shape-same-vs-cross-node/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/shape-same-vs-cross-node/README.md)
