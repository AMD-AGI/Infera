# Best shape: 4+4 PP4xTP1 prefill + TP4/DPA4 EAGLE decode, cross-node

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/shape-4plus4-pp4-dpa4/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 30 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/shape-4plus4-pp4-dpa4/items/env/environment.md)

## Results

The source headline reports AgentX total tok/s per GPU (8 GPUs, simulated MTP acceptance 2.99): 48,204 (llr37 config, mean of 3 at C104; best single 48,713). Recorded reference: 37,392 (llr1, teammate kit reproduced at C80). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/shape-4plus4-pp4-dpa4/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/shape-4plus4-pp4-dpa4/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/shape-4plus4-pp4-dpa4/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/shape-4plus4-pp4-dpa4/README.md)
