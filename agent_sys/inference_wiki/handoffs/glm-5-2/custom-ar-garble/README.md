# Correct capture-copy-in path for custom all-reduce

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic` `main-kernel:all-reduce`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/custom-ar-garble/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

Verified corrected capture-copy-in applied to the recorded custom all-reduce path; quality checked on native output.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/custom-ar-garble/items/env/environment.md)

## Results

- **agg car-arcopy (V1)** — 0.975 correct, 0 garbled /200.

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/custom-ar-garble/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/custom-ar-garble/items/command)

## Limitations

Applicable correctness repair and native-output gate, rather than a throughput claim.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/custom-ar-garble/README.md)
