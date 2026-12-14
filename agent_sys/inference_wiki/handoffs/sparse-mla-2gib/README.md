# Triton sparse MLA slow path when the KV pool tensor > 2 GiB

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/sparse-mla-2gib/README.md)

## Purpose

When it applies: a gather-heavy attention / indexer kernel compiled by Triton on AMD GPUs whose KV (or index) pool is one tensor larger than 2^31 bytes, and that kernel is a large share of the step. Quick check for a new model: per-layer pool bytes = device pool tokens per rank x KV bytes per token per layer; if it is > 2^31 (2.147 GB), the kernel is exposed.

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/sparse-mla-2gib/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/sparse-mla-2gib/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/sparse-mla-2gib/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/sparse-mla-2gib/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/sparse-mla-2gib/README.md)
