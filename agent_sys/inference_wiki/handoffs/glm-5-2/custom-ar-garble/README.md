# Case: decode custom all-reduce garbles the MTP path

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic` `main-kernel:all-reduce`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/custom-ar-garble/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 14 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/custom-ar-garble/items/env/environment.md)

## Results

The source headline reports coherent replies / min per-rank real spec_accept_length (16 or 8 identical temperature-0 requests): R05 decode --disable-custom-all-reduce: 8/8, min 2.8625. Recorded reference: R03 custom AR on: 0/16, min 1.00. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/custom-ar-garble/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/custom-ar-garble/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/custom-ar-garble/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/custom-ar-garble/README.md)
