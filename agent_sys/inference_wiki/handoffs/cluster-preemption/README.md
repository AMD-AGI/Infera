# Cluster allocation and preemption

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/cluster-preemption/README.md)

## Purpose

Bottleneck / architecture it applies to: none. It is the operational frame of every measurement, independent of model, PD shape and accelerator. It matters most when one round is long (here: cold bring-up 25-55 min + a fresh 3600 s A1 bench + a scored 3600 s A2 bench on the warm stack = ~3.5 h of node time per round; one 3600 s bench ~86-90 min of wall time).

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/cluster-preemption/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/cluster-preemption/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/cluster-preemption/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/cluster-preemption/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/cluster-preemption/README.md)
