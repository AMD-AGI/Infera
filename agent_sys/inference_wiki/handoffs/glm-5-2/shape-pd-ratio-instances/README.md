# P:D ratio and instance count (1P1D, 2P1D, 3P1D, P:D>1, DEP decode)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/shape-pd-ratio-instances/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 18 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/shape-pd-ratio-instances/items/env/environment.md)

## Results

The source headline reports tok/s/GPU (all P+D GPUs, incl. cache-hit input; simulated MTP acceptance 3.61): 1P1D (1 x TP4/DPA4 prefill + TP8/DPA8 decode, 12 GPUs) C64 = 23,241. Recorded reference: 2P1D (2 x TP4/DPA4 prefill + TP8/DPA8 decode, 16 GPUs) C64 = 18,202. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/shape-pd-ratio-instances/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/shape-pd-ratio-instances/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/shape-pd-ratio-instances/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/shape-pd-ratio-instances/README.md)
