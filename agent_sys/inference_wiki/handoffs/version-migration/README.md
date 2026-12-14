# Engine version migration: relax, then step back

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/version-migration/README.md)

## Purpose

This node is a **method** for moving a working PD-disaggregated serving recipe onto a new inference-engine version (here SGLang v0.5.19 -> v0.5.21, later v0.5.22) without losing weeks to a tangle of simultaneous failures. It applies to any model, any engine bump and any bottleneck: the problem it solves is "the new base does not even complete one benchmark run, and several unrelated faults are stacked on top of each other".

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/version-migration/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/version-migration/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/version-migration/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/version-migration/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/version-migration/README.md)
