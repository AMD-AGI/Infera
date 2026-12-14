# PD-disaggregated AgentX throughput tuning knowledge tree (distilled from GLM-5.2 on MI355X, SGLang + Mooncake RDMA: 20.7k -> 48.2k tok/s/chip)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/root/README.md)

## Purpose

This is the entry of the PD-AgentX knowledge base. It was distilled from a six-week campaign (2026-09-18 .. 2026-10-28) that raised GLM-5.2-MXFP4 (MoE + MLA + DSA sparse attention + NextN MTP draft) served with prefill/decode disaggregation (SGLang PD, KV over Mooncake RDMA) on MI355X for the InferenceX AgentX agentic-coding replay from **20,711 tok/s/chip at C40 (2026-09-18)** to **48,204 tok/s/chip at C104, mean of 3 (2026-10-27/28)**.

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/root/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/root/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/root/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/root/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/root/README.md)
