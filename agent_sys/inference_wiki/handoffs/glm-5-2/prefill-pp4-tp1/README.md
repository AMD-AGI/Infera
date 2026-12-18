# PP4 x TP1 prefill instead of TP4/DP4-attention prefill

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/prefill-pp4-tp1/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 18 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/prefill-pp4-tp1/items/env/environment.md)

## Results

The source headline reports AgentX total tok/s per GPU (8 GPUs), single run: 27426. Recorded reference: dcpx11 25,197 (TP4/DP4-attention prefill + DCP4 decode). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/prefill-pp4-tp1/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/prefill-pp4-tp1/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/prefill-pp4-tp1/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/prefill-pp4-tp1/README.md)
