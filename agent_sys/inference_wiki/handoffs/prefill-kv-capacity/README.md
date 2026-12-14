# Prefill device KV / prefix-cache capacity as the lever

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/prefill-kv-capacity/README.md)

## Purpose

Transferability: **[agnostic for high prefix-reuse workloads]** (any model, any engine with a prefix cache on the prefill leg). The children add architecture-specific ways to buy capacity: `offloaderv2` is [arch:MoE], `hicache` is [agnostic] with a [arch:DSA] memory caveat. The numbers are GLM-5.2 specific.

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/prefill-kv-capacity/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/prefill-kv-capacity/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/prefill-kv-capacity/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/prefill-kv-capacity/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/prefill-kv-capacity/README.md)
