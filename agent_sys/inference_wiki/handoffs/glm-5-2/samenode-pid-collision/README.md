# Verified independent process namespace for co-located workers

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:auxiliary` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/samenode-pid-collision/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

This is a debugging case from bring-up, not a throughput lever. It applies whenever two GPU engine containers (prefill and decode legs of one PD deployment, or two prefill instances) run on the **same node** with a shared host network namespace (`--network host`) and/or `--ipc host`, each in its **own private PID namespace** (the docker default), and talk to each other through HIP IPC (RCCL P2P channels, Mooncake HIP transport for KV).

Transferability: **[specific: ROCm 7.2.0 ROCr + CLR (hipamd)]** for the two mechanisms; **[agnostic]** for the method and for the rule "anything keyed by a PID collides across containers that share a network or IPC namespace but not a PID namespace".

What happened on GLM-5.2 (MI355X x8, one node, prefill GPU0-3 / decode GPU4-7, each leg TP4 with 4 attention-DP ranks). From 2026-09-22 to 2026-10-10 it was handled as a start-order "race": a `/health` start gate for leg 2, then a decode retry. Plain RCCL, torch and pynccl probes all passed on the failing node. The root cause was an identity collision. Both containers start their rank processes at the same low PIDs, and ROCm uses the bare PID as a node-wide identity in two places:

1. **Export side (default dma-buf IPC).** ROCr binds an abstract unix socket named `"\0hsa<getpid()>"`. Abstract sockets live in the network namespace, which is shared (`--network host`). A decode rank whose in-container PID equals a prefill rank's PID cannot bind, so `hipIpcGetMemHandle` returns "invalid argument". This was shown by a `/proc/net/unix` census, a decode-solo control and a socket-squat micro-test, plus a ROCr source read. 2. **Import side (both IPC modes).** CLR writes the exporter's PID into the IPC handle. `hipIpcOpenMemHandle` returns `hipErrorInvalidContext` (201) when that PID equals the importer's own PID (a "same process" guard). This was shown by a CLR source read and a two-container PID-1/PID-1 test. So switching to legacy IPC (`HSA_ENABLE_IPC_MODE_LEGACY=1`) moves the failure from init to the first KV transfer. It does not fix it.

Successful process namespace and launch correction.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/samenode-pid-collision/items/env/environment.md)

## Results

- **R022** — Matched pair reproduced error 201 without the offset. With offset 30000 the loop passed in 7.9 seconds with correct data in both directions.
- **e1c, e2b4 and e2c** — Decode launched on the first try in all three runs. Error 201 and KV failure counts were zero.

- **R017 --pid host + default IPC (v0.5.19)** — 1/1 pass, burst 64/64 16.2 s, 0 ns-PID collisions (reference: 0/4).
- **teammate 2P1D kit: prefill 1 burns 30,000 PIDs** — fixed (their note).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/samenode-pid-collision/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/samenode-pid-collision/items/command)

## Limitations

Successful process namespace and launch correction.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/samenode-pid-collision/README.md)
