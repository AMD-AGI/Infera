# Node preflight and health

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:auxiliary`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/node-preflight/README.md)

## Purpose

Bottleneck / architecture it applies to: none in particular. It is a gate in front of every measurement, on any model, any PD shape, any accelerator. The specific checks (rocm-smi / amd-smi, ionic RDMA, amdgpu driver, aiter JIT caches) are ROCm/MI355X examples; the list itself transfers.

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/node-preflight/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/node-preflight/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/node-preflight/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/node-preflight/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/node-preflight/README.md)
