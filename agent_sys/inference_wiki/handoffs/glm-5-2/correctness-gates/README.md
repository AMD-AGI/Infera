# Correctness gates with real acceptance

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:auxiliary` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/correctness-gates/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 20 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/correctness-gates/items/env/environment.md)

## Results

The source headline reports 23-test long-context suite passed with real acceptance on the best same-node perf config (cx90): 22/23 (the FAIL = reasoning exhausted max_tokens 4096). Recorded reference: same config with simulated acceptance 3.61 (text garbled by design). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/correctness-gates/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/correctness-gates/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/correctness-gates/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/correctness-gates/README.md)
