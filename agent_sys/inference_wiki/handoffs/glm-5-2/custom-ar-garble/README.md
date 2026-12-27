# Correct capture-copy-in path for custom all-reduce

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:aggregated` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:aggregated` `scope:di` `stage:all` `workload:agentic` `main-kernel:all-reduce`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/custom-ar-garble/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The teammate’s second-hand aggregated DPA record tests native output after correcting the custom all-reduce capture copy-in path.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/custom-ar-garble/items/env/environment.md)

## Results

- **agg car-arcopy (V1), second-hand** — GSM8K 0.975 and 0/200 garbled. With MTP on, GSM8K 0.980 and 0/200 garbled.

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/custom-ar-garble/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/custom-ar-garble/items/command)

## Limitations

The teammate measured correctness on aggregated DPA. Disabling custom all-reduce in PD was a separate control. No throughput gain was established.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/custom-ar-garble/README.md)
