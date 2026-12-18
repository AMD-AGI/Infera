# Same-node KV over HIP IPC/XGMI and its unexplained slowness

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:analysis` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/same-node-hip-ipc/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/same-node-hip-ipc/items/env/environment.md)

## Results

The source headline reports AgentX tok/s/chip, A2, same-node HIP/XGMI KV vs same config split cross-node over RDMA: cross-node G4 24,362 / 24,896 (g3x1 with extra prefill changes 25,376). Recorded reference: same-node mean of 3 = 21,289 (20,516-21,814). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/same-node-hip-ipc/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/same-node-hip-ipc/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/same-node-hip-ipc/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/same-node-hip-ipc/README.md)
