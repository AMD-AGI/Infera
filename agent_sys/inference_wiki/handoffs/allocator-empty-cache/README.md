# Caching-allocator reserve growth and the all-rank empty_cache patch

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/allocator-empty-cache/README.md)

## Purpose

Transferability: **[agnostic]** (any PyTorch caching-allocator server) for the diagnosis (log allocated vs reserved vs device free) and the rule "release on every rank". The 6 GiB / 8-iteration numbers and the gain are **[specific]** to GLM-5.2 DCP4 decode on MI355X (ROCm).

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/allocator-empty-cache/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/allocator-empty-cache/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/allocator-empty-cache/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/allocator-empty-cache/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/allocator-empty-cache/README.md)
