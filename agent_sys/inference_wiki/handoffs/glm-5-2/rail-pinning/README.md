# Same-rail NIC pinning on rail-isolated fabrics

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:analysis` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/rail-pinning/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/rail-pinning/items/env/environment.md)

## Results

The source headline reports per-GPU byte-verified Mooncake GPU-memory WRITE, 8 GPUs x 2 directions: 16/16 verified on each pinned rail (ionic_2/3/4/5). Recorded reference: stock shared NIC list, auto HCA choice: 8/16 pass (GPUs 4-7 transfer_failed both directions). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/rail-pinning/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/rail-pinning/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/rail-pinning/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/rail-pinning/README.md)
