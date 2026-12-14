# Correctness gates with real acceptance

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:auxiliary`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/correctness-gates/README.md)

## Purpose

What this node is: the set of functional checks that must pass, with REAL speculative (MTP) acceptance, before a PD deployment is switched to simulated acceptance for throughput runs, and again whenever a change touches the KV path (transfer, cache tiers, eviction), the speculative path, collectives, or decode kernels. It is a method node, not a throughput lever: it decides whether a throughput number may be kept at all.

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/correctness-gates/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/correctness-gates/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/correctness-gates/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/correctness-gates/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/correctness-gates/README.md)
