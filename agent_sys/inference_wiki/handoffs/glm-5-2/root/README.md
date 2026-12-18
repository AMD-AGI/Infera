# PD-disaggregated AgentX throughput tuning knowledge tree (distilled from GLM-5.2 on MI355X, SGLang + Mooncake RDMA: 20.7k -> 48.2k tok/s/chip)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:analysis` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/root/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 11 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/root/items/env/environment.md)

## Results

The source headline reports AgentX total tok/s per GPU (input incl. cache hits + output, all 8 P+D GPUs, 3600 s), simulated MTP acceptance: 48204. Recorded reference: 20,711 (2026-09-18, C40, cross-node 1P1D P4D4, TP4/DP4 DP-attention both legs, EAGLE 5/1/6, sim acceptance 3.61, SGLang v0.5.19-based). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/root/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/root/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/root/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/root/README.md)
