# P:D ratio and instance count (1P1D, 2P1D, 3P1D, P:D>1, DEP decode)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/shape-pd-ratio-instances/README.md)

## Purpose

This node is about how many prefill instances and how many decode GPUs to deploy, and in what ratio, for a PD-disaggregated agentic (AgentX) workload. It applies once the shape of each leg is fixed (TP/DP/PP layout, see the sibling nodes). The question it answers is "should the next GPUs go to prefill or to decode, and at which concurrency does the answer change?".

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/shape-pd-ratio-instances/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/shape-pd-ratio-instances/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/shape-pd-ratio-instances/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/shape-pd-ratio-instances/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/shape-pd-ratio-instances/README.md)
