# Same-node P and D containers: PID, port and IPC collisions

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:auxiliary` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/same-node-colocation/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

This node covers what breaks when two engine containers of one PD deployment run on the **same node**: a prefill leg and a decode leg (the "same-node 1P1D" shape, e.g. prefill GPU0-3 / decode GPU4-7 of one 8-GPU node), or two prefill instances on one node. The containers share the host network namespace (`--network host`), usually the IPC namespace (`--ipc host`), the node's single IP, and the filesystem. Each still has its own private PID namespace (the docker default). Every identity that a cross-node deployment gets for free (node name, IP, port block, PID, cache dir) now has to be made unique by hand.

It is a bring-up pitfall, not a throughput lever. No throughput delta is claimed anywhere in this branch. On GLM-5.2 it cost about 2.5 weeks of misreading (2026-09-22 to 2026-10-10) before the main failure was explained.

Transferability: - **[agnostic]** for the rule and the checklist: list every per-process / per-instance identity (port blocks, ephemeral ports, PIDs, abstract sockets, shm names, cache dirs, harness uniqueness checks), make each one disjoint across co-located containers, and assert it at every bring-up. - **[specific: SGLang]** for the port numbers (`--port + 233` derived block). - **[specific: ROCm 7.2.0]** for the PID collision points (ROCr `@hsa<pid>` socket, CLR same-PID guard 201); details in the child handoff `samenode-pid-collision`.

Successful corrected co-location procedure.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/same-node-colocation/items/env/environment.md)

## Results

- **C5 teammate extra prefill worker** — internal DP event ports 25539-25546 vs KV publisher 25541: Address already in use after HTTP health.

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/same-node-colocation/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/same-node-colocation/items/command)

## Limitations

Successful corrected co-location procedure.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/same-node-colocation/README.md)
