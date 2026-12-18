# Phase 3 (10-19..10-22): transfer instrumentation, index_share MAF fix, cross-node g3x1 25.5k

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/case-crossnode-g3x1/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/case-crossnode-g3x1/items/env/environment.md)

## Results

The source headline reports AgentX tok/s/chip (request_metrics.throughput.per_gpu.total_tput_tps, 8 GPUs): g3x1 A1 25,524 / A2 25,376. Recorded reference: v0.5.19 same-node C40 fresh stack 21,032 (triton 0923). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/case-crossnode-g3x1/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/case-crossnode-g3x1/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/case-crossnode-g3x1/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/case-crossnode-g3x1/README.md)
