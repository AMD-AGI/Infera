# Prefill HiCache (host KV tier)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/hicache/README.md)

## Purpose

Transferability: **[agnostic]** for the idea, the measurement method and the write-policy / eviction findings (any SGLang HiCache deployment); **[specific ROCm / SGLang]** for the host-pool registration and GTT traps (`hicache-host-pool`); **[arch:DSA]** for the extra indexer host pool (+~23 % over `--hicache-size`) that sparse- attention models with an indexer carry on top of the KV pool.

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/hicache/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/hicache/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/hicache/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/hicache/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/hicache/README.md)
