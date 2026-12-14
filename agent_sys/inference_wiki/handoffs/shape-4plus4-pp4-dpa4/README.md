# Best shape: 4+4 PP4xTP1 prefill + TP4/DPA4 EAGLE decode, cross-node

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/shape-4plus4-pp4-dpa4/README.md)

## Purpose

This node is the deployment shape that carried the GLM-5.2 PD AgentX campaign from 37.4k to 48.2k tok/s/chip: **one prefill instance on 4 GPUs of node A (pipeline parallel PP4 x TP1) and one decode instance on 4 GPUs of node B (TP4 with DP4 attention, EP1, EAGLE/NextN MTP), KV moved cross-node by Mooncake over RDMA, an 8-GPU denominator.**

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/shape-4plus4-pp4-dpa4/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/shape-4plus4-pp4-dpa4/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/shape-4plus4-pp4-dpa4/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/shape-4plus4-pp4-dpa4/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/shape-4plus4-pp4-dpa4/README.md)
