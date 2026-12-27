# DCP pack timing with cached metadata and a no-wait gather stream

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:dcp` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/dcp-pack-fix/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

This node is one KV-transfer lever. It applies when the decode leg uses decode context parallelism (DCP) and the prefill is a non-DCP layout, so each prefill rank must gather its strided KV rows into a dest-contiguous staging buffer (the "DCP pack", `try_pack_dcp_src` in SGLang `disaggregation/common/dcp_pack.py`) before every RDMA send to each decode rank. Transferability: **[layout:DCP under PD]** (MLA, or GQA with kv_heads < attn_TP; measured on MLA). The mechanism behind it is **[agnostic]**: any small staging kernel on the KV-send critical path that waits on the compute default stream picks up the prefill forward's latency.

On GLM-5.2 (MI355X, SGLang overlay 93034eba91, cross-node <prefill-node> -> <decode-node>, AgentX C56), changing only the decode leg to DCP4 (dcpx6, the first DCP4 cross-node run) gave 19,691 tok/s/chip, against 25,524 with the DPA4 decode (g3x1, the previous best stack). KV transfer p50 was 21.29 s against 1.00 s, and the wire was mostly idle. The measured pack comparison held sender-queue sharding fixed. Log-only timers at the send boundary then showed the GPU pack taking **91 % of send time, 77.6 ms per pack**. The kernel itself takes 0.66 ms on an idle GPU, so most of the 77.6 ms was not kernel work (read as queueing; the wait itself was not traced). The fix keeps pack metadata cached on the device, stages the row indices pinned and non_blocking, runs the gather on a priority -1 stream, and drops the default-stream wait. Pack time went 77.6 -> 0.6 ms and KV transfer p50 12.29 -> 0.93 s. The unqualified serving score went 19,997 -> 24,753 (+23.8 %, one run each, simulated acceptance 3.61).

Only pack timing is qualified. The no-wait bundle used simulated acceptance 3.61. Producer ordering on PP layouts remains unproven. SGLang PR #46819 retained the producer wait and completion sync, so its metadata microbenchmark cannot establish the same transfer or serving gains.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/dcp-pack-fix/items/env/environment.md)

## Results

- **dcpx10** — 0.6 ms/pack and KV transfer p50 0.93 s (reference: dcpx8c 77.6 ms/pack and 12.29 s).
- Unqualified serving score, one run each, simulated acceptance 3.61: dcpx8c 19,997, dcpx10 24,753.

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/dcp-pack-fix/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/dcp-pack-fix/items/command)

## Limitations

Only pack timing is qualified. The no-wait bundle used simulated acceptance 3.61. Producer ordering on PP layouts remains unproven. SGLang PR #46819 retained the producer wait and completion sync, so its metadata microbenchmark cannot establish the same transfer or serving gains.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/dcp-pack-fix/README.md)
