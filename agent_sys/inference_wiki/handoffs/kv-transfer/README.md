# KV transfer (Mooncake over RDMA / HIP IPC)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/kv-transfer/README.md)

## Purpose

This is the overview handoff of the KV-transfer branch: everything between "the prefill leg finished computing a request's KV" and "the decode leg holds that KV and can start decoding". It covers the transport (Mooncake over RoCE RDMA cross-node, Mooncake HIP IPC / XGMI same-node), the NIC/rail routing, the SGLang sender path (transfer queues, chunk events, DCP packing), the metrics that describe it, and its failure modes (timeouts, wedges, stale sessions).

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/kv-transfer/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/kv-transfer/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/kv-transfer/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/kv-transfer/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/kv-transfer/README.md)
