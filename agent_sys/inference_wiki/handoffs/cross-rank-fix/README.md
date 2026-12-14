# Cross-rank transfer failures: dest-local rail, dest-pinned HCA, MC_IB_TIMEOUT=18

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/cross-rank-fix/README.md)

## Purpose

This node covers one reliability lever on the KV-transfer path. It is the precondition for every PD shape in which a prefill rank sends KV to a decode rank with a *different* index ("cross-rank").

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/cross-rank-fix/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/cross-rank-fix/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/cross-rank-fix/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/cross-rank-fix/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/cross-rank-fix/README.md)
