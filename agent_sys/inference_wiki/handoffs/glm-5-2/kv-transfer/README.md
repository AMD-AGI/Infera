# KV transfer (Mooncake over RDMA / HIP IPC)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/kv-transfer/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

This is the overview handoff of the KV-transfer branch: everything between "the prefill leg finished computing a request's KV" and "the decode leg holds that KV and can start decoding". It covers the transport (Mooncake over RoCE RDMA cross-node, Mooncake HIP IPC / XGMI same-node), the NIC/rail routing, the SGLang sender path (transfer queues, chunk events, DCP packing), the metrics that describe it, and its failure modes (timeouts, wedges, stale sessions).

Transferability: **[agnostic structure; Mooncake / ionic leaves are specific]**. The decision procedure and the lessons transfer to any PD-disaggregated deployment; the env-var names, NIC names and patch details are specific to SGLang + Mooncake on MI355X with AMD ionic RoCE NICs.

Takeaway for a new model: in an agentic multi-turn workload the whole context KV is re-sent on every turn (GLM-5.2: about 5-8 GB per request), so KV transfer looks like the obvious suspect. Before anything else compute wire demand = per-token KV cell x mean ISL (whole context, decode radix off) x qps and compare it with the summed rail line rate. GLM-5.2 (MLA+fp8, ~48-55 KB/token) used ~8 %; a bf16 GQA cell can be ~6.8x larger (bottleneck-diagnosis.md section 2.2), so the send-boundary-first order below holds only when demand is well below line rate. On GLM-5.2 the wire was never the limit (1 s NIC counters over a ~2-min window of llr7r, the profiled replicate of the 41.7k llr7 config: 8.2 % of line rate on average, 0 retransmits; single sample; the dcpx series showed 2.5-3.9 GB/s per rail over full runs). What did limit or break transfer was always at the send boundary or in routing: (1) unreachable NIC pairs on a rail-isolated fabric, (2) receive-side NIC drops under cross-socket writes and NIC fan-in (a teammate's RCA, second-hand), (3) a degenerate sender-queue shard key that left one transfer worker active per prefill rank, (4) a staging (pack) kernel that waited behind compute on the default stream, (5) a slow same-node HIP peer-copy path. So: first make every prefill-rank x decode-rank pair transfer correctly, then diagnose with the sender's own queue and sub-step timers, and only then consider bandwidth. A transfer fix raises throughput only when transfer is on the critical path; when decode is the bottleneck it moves TTFT, not the score.

Correctness-qualified positive experimental effect in its recorded scope.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/kv-transfer/items/env/environment.md)

## Results

- **dcpx6 A1** — All four destination rails were registered on both legs. No transfer failures or per-token fallback were recorded.
- **MR size** — The teammate’s standalone test saw EINVAL on 2/632 buffers before the 1 GiB MR cap. Registration succeeded with the cap.

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/kv-transfer/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/kv-transfer/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/kv-transfer/README.md)
