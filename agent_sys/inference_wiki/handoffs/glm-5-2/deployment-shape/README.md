# Deployment shape and topology

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/deployment-shape/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 23 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/deployment-shape/items/env/environment.md)

## Results

The source headline reports AgentX total tok/s per GPU (all P+D GPUs; simulated MTP acceptance): 4+4 PP4xTP1 prefill + TP4/DPA4 EAGLE 3/1/4 decode, cross-node, C104 = 48,204 (llr37, mean of 3). Recorded reference: first baseline 1P1D P4D4 cross-node TP4/DP4 DPA both legs, C40 = 20,711 (2026-09-18). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/deployment-shape/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/deployment-shape/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/deployment-shape/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/deployment-shape/README.md)
