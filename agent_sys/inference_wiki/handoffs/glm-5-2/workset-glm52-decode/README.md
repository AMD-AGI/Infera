# GLM-5.2 decode operator workset (phase 2): profile -> distribution-weighted operator workset

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:workset-extraction` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Archived record](../../../tasks/operator_workset_extraction/assets/examples/workset-glm52-decode/README.md)

**Producing task** [operator_workset_extraction](../../../tasks/operator_workset_extraction/README.md)

## Purpose

Worked example of **operator extraction**: turning decode-loop profiles into an *operator workset* that a kernel optimizer (a human, an agent, KernelForge) can work on one operator at a time. The workset holds, per operator: a definition (axes, dtypes, inputs/outputs, a torch reference), the shapes it is called with at the live operating point, how often per decode iteration, the probability of each shape, and the operator's share of the iteration.

## Run and environment

- [Recorded environment](../../../tasks/operator_workset_extraction/assets/examples/workset-glm52-decode/items/env/environment.md)

## Results

- [Recorded result](../../../tasks/operator_workset_extraction/assets/examples/workset-glm52-decode/items/result/summary.json)

## Reproduction

- [Archived command](../../../tasks/operator_workset_extraction/assets/examples/workset-glm52-decode/items/command)

## Limitations

## Evidence

- [Primary evidence record](../../../tasks/operator_workset_extraction/assets/examples/workset-glm52-decode/README.md)
- [Related archive copy 1](../../_pd-archive/assets/handbook/handoffs/workset-glm52-decode/README.md)
