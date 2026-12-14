# Fresh vs warm stack protocol (A1 fresh, flush, A2 scored)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/warm-stack-protocol/README.md)

## Purpose

Where it applies: any closed-loop benchmark of a disaggregated (or colocated) server whose decode keeps process state across requests: KV pools, speculative-decoding draft pools, allocator / graph state, host caches. It matters most when the decode step is the binding stage (our C40 same-node runs: decode busy 93-96 %).

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/warm-stack-protocol/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/warm-stack-protocol/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/warm-stack-protocol/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/warm-stack-protocol/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/warm-stack-protocol/README.md)
