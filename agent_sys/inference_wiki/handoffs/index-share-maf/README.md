# Case: index_share decode memory access fault

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/index-share-maf/README.md)

## Purpose

This is a correctness/stability case study. With GLM-5.2's model-config switch `index_share_for_mtp_iteration=true` (reuse the DSA indexer top-k across EAGLE MTP draft steps; it is the model default in `config.json`), the PD **decode** worker died non-deterministically, 6-100 min into sustained AgentX load (most faults at 23-71 min), with

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/index-share-maf/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/index-share-maf/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/index-share-maf/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/index-share-maf/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/index-share-maf/README.md)
