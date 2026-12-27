# Node preflight and health

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:auxiliary` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/node-preflight/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What this node is: the readiness check run on every GPU node before a PD bring-up or a benchmark round, and the health evidence that decides whether a bad number is a result or a broken machine. On GLM-5.2 (MI355X, SGLang + Mooncake RDMA, shared cluster nodes) several runs were spoiled or put in doubt by node state: a run on a GPU that later showed 13.2 M correctable HBM ECC errors was the lowest score of its series and was voided (whether the ECC state caused the low score is not established); a foreign container that re-launched an 8-GPU job every few minutes let a launch start on top of it; a driver-specific SDMA hang froze weight load; one node segfaulted every scheduler while an identical node served.

Bottleneck / architecture it applies to: none in particular. It is a gate in front of every measurement, on any model, any PD shape, any accelerator. The specific checks (rocm-smi / amd-smi, ionic RDMA, amdgpu driver, aiter JIT caches) are ROCm/MI355X examples; the list itself transfers.

Transferability: [agnostic] for the checklist and the rules (two idle readings, ECC as a launch gate, the node is a variable, re-validate only what changed); [specific ROCm/MI355X] for the exact commands, thresholds, the amdgpu 6.16.13 `HSA_ENABLE_SDMA=0` workaround and the ionic RDMA probe details.

Verified launch/runtime checks.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/node-preflight/items/env/environment.md)

## Results

- **sdma-hang-amdgpu-6.16.13** — weight load 83 s with HSA_ENABLE_SDMA=0 (reference: 38 s on an amdgpu 6.14.14 node with SDMA on; hang without the env).
- **debug-agent-abort** — rocm-dbgapi fatal os_queue_packet_id aborted a prefill scheduler.
- **e1b-foreign-loop** — launched into a gap of a foreign 8-GPU loop; killed.
- **unfailable-health-test** — rocm-smi --showproductname used to call a node healthy while allocation hung.

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/node-preflight/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/node-preflight/items/command)

## Limitations

Verified launch/runtime checks.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/node-preflight/README.md)
