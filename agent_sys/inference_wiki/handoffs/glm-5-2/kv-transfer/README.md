# KV transfer (Mooncake over RDMA / HIP IPC)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/kv-transfer/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 10 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/kv-transfer/items/env/environment.md)

## Results

The source headline reports RDMA load at the 41.7k stack (sender tx sum, 1 s NIC counters): mean 16.35 GB/s, p90 33.45, max 65.90 = 8.2 % of line rate; retx and ack_timeout deltas 0. Recorded reference: line rate of the 4 x 400 Gb/s rails in use. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/kv-transfer/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/kv-transfer/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/kv-transfer/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/kv-transfer/README.md)
