# Concurrency sweep; re-sweep after every stack change

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/concurrency-sweep/README.md)

## Purpose

What this node is: the client concurrency (CONC = number of parallel AgentX trajectory lanes in the closed-loop benchmark) treated as a first-class tuning knob of a PD-disaggregated deployment, plus the signatures that tell you when you are past the throughput peak (inline sub-node `saturation-signatures`).

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/concurrency-sweep/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/concurrency-sweep/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/concurrency-sweep/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/concurrency-sweep/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/concurrency-sweep/README.md)
