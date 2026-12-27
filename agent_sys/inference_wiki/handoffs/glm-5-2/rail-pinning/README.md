# Same-rail NIC pinning on rail-isolated fabrics

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:analysis` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/rail-pinning/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What this node is: the configuration that makes PD KV transfer work at all on an RDMA fabric whose rails are physically isolated (NIC_k on one node reaches only NIC_k on the other node). It is a bring-up / correctness lever for the KV-transfer path, not a throughput lever: without it some GPU pairs are unreachable (transfers fail), with it every pair works. It applies before any throughput tuning, to any PD deployment whose prefill and decode legs talk over a multi-rail RDMA fabric.

Transferability: **[agnostic for rail-isolated RDMA]**. The structure (independent HCA choice at the two ends + isolated rails = unreachable pairs; pin GPU -> NIC on both ends; align request routing with rails; verify per GPU) transfers to any model and any engine using Mooncake (or any transfer engine with per-end NIC auto-discovery). The concrete NIC names (`ionic_*`), the GPU<->NIC table, the IPv6-only GID detail and the rail-id hextet are specific to the fabric GLM-5.2 was tuned on.

Takeaway for a new model: before launching the engine on a new cluster, (1) measure the NIC reachability matrix (which local NIC reaches which remote NIC), (2) if rails are isolated, never leave HCA choice to auto-discovery: pass a per-GPU JSON map to `--disaggregation-ib-device` on BOTH legs (keys = container-local visible GPU index), set `MC_TE_FILTERS` to the plain NIC list explicitly, set the GID index explicitly, (3) make the router send prefill DP rank i to decode DP rank i (or use the Mooncake cross-rank fix), and (4) verify with a byte-checked GPU-memory transfer on every GPU in both directions and with the engine's own startup log. On GLM-5.2 this turned "GPUs 4-7 transfer_failed in both directions" into "16/16 verified on each of the four probed rails (ionic_2/3/4/5)", and the pinned deployments ran with 0 cross-rail failures. Pinning is the stock-Mooncake answer; it constrains the layout to symmetric rank-i -> rank-i shapes.

Verified traffic/rail identity and transport gate.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/rail-pinning/items/env/environment.md)

## Results

- **preflight pin ionic_4** — 16/16 verified; NUMA-local 41.08-41.13 GB/s, others 29.06-31.30 (reference: run1).
- **preflight pin ionic_2/3/5** — 16/16 verified each (reference: run1).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/rail-pinning/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/rail-pinning/items/command)

## Limitations

Verified traffic/rail identity and transport gate.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/rail-pinning/README.md)
