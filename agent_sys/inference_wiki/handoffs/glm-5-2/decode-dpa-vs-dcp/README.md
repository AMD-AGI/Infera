# Decode layout: DP-attention (DPA4) vs decode context parallel (DCP4)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:dcp` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/decode-dpa-vs-dcp/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 18 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/decode-dpa-vs-dcp/items/env/environment.md)

## Results

The source headline reports AgentX tok/s/chip (total / 8 GPUs), DCP4 decode vs DPA4 decode, only the decode leg switched, sim acceptance 3.61: 31076. Recorded reference: ppda1 DPA4 decode 34,288 (PP4 x TP1 prefill). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/decode-dpa-vs-dcp/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/decode-dpa-vs-dcp/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/decode-dpa-vs-dcp/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/decode-dpa-vs-dcp/README.md)
