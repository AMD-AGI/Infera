# Phase 2 (10-09..10-19): v0.5.21 same-node capacity push to 23.8k

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/case-v0521-samenode/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/case-v0521-samenode/items/env/environment.md)

## Results

The source headline reports AgentX tok/s/chip (request_metrics.throughput.per_gpu.total_tput_tps, 8 GPUs, 3600 s full mode): ofg4b A2 23,771 (prefill OffloaderV2 G4K1 step 1 on the pf90 recipe). Recorded reference: e2g A2 22,114 (v0.5.21 same-node, C40, warm-stack protocol). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/case-v0521-samenode/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/case-v0521-samenode/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/case-v0521-samenode/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/case-v0521-samenode/README.md)
