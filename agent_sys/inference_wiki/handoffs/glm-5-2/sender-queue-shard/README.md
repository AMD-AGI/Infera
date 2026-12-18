# Sender transfer-queue sharding (one active worker per DP)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/sender-queue-shard/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/sender-queue-shard/items/env/environment.md)

## Results

The source headline reports AgentX tok/s/chip (A1, sim acceptance 3.61): 21302. Recorded reference: dcpx6 (DCP4 decode, stock port-sum shard) 19,691. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/sender-queue-shard/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/sender-queue-shard/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/sender-queue-shard/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/sender-queue-shard/README.md)
