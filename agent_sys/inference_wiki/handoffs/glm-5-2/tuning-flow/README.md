# PD-AgentX tuning flow for a new model

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:analysis` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/tuning-flow/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

Reproduce an admissible baseline and identify the binding stage with measured queue and runtime observations. Evaluate eligible one-variable changes within their validated measurement and correctness scope. The current serving workflow provides reusable experiment and validation procedures.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/tuning-flow/items/env/environment.md)

## Results

See the retained procedural [source projection](../../_pd-archive/assets/handbook/handoffs/tuning-flow/README.md) and the current [serving workflow](../../../workflows/serving-optimization/README.md).

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/tuning-flow/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/tuning-flow/README.md)
