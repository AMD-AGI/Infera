# Same-node KV over HIP IPC/XGMI and its unexplained slowness

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:analysis` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/same-node-hip-ipc/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What this node is: the KV-cache path between a prefill leg and a decode leg that share ONE 8-GPU MI355X node (prefill GPU0-3, decode GPU4-7, "same-node 1P1D P4D4"), when the KV library is Mooncake. On one host Mooncake does not use the NIC at all: it copies GPU-to-GPU over XGMI through HIP IPC-mapped device memory. This node records (a) how that path is selected and how to force / verify it, (b) the traps that break it (silent RDMA loopback failure, wrong env names, IPC-mode mismatch, interior-registration misplacement fixed by Mooncake PR #4340), and (c) the central open problem: in production the same-node transfer ran at 2.62 GiB/s per Mooncake call (1-4 GiB/s per prefill DP; 4.89 GiB/s median per copy on the GPU) while an idle microbenchmark at the production call geometry ran at 57-63 GB/s, and the cause was never established. Splitting the same engine config across two nodes over RDMA gave +14.4..+16.9 % (+19.2 % with additional prefill changes) at C56 (confounded: node pair, decode NUMA placement, cross-node ISL 4-7 % lower), which is why the campaign left the same-node shape.

Bottleneck / architecture it applies to: any PD deployment where both legs sit on one host and the KV library has an intra-node GPU-IPC transport (Mooncake HipTransport on ROCm here; the same questions apply to CUDA IPC / NVLink transports). It matters when the KV send stage is on the TTFT critical path (here: whole-context KV of p50 ~4.8-5.4 GB per request re-sent every agent turn).

Correctness-qualified positive experimental effect in its recorded scope.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/same-node-hip-ipc/items/env/environment.md)

## Results

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/same-node-hip-ipc/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/same-node-hip-ipc/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/same-node-hip-ipc/README.md)
