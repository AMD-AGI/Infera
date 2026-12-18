# Muse TP8 runtime baseline recovery with SDMA

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `main_propose:e2e` `arch:moe` `attention:full` `attention:swa` `bottleneck:runtime` `engine:sglang` `evidence:bundled-packup` `evidence:historical` `goal:max-tput` `hardware:mi355x` `layout:aggregated` `method:experiment-review` `model:muse-spark-open` `moe:routed` `scope:aggregated` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](content/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

Compare slow and restored aggregate TP8 runtime baselines with an SDMA setting change.

## Run and environment

[Recorded environment](content/items/env/environment.md) records the 1020 image, model and eight-GPU deployment.

## Results

The source records two SDMA comparison groups, with +27.48% and +24.98% relative to their own controls. This is recovery of the observed slow runtime regime; the underlying mechanism is unresolved.

[Original measurements and comparison boundaries](content/items/result/summary.json)

## Reproduction

Run `sh content/items/command` from this handoff with Python and jsonschema. The replay checks the retained statement, arithmetic and source references on CPU. The original deployment inputs remain scoped to the source record.

Relevant Task: [serving-experiment](../../../tasks/serving-experiment/README.md), [agentx_experiment_review](../../../tasks/agentx_experiment_review/README.md).

## Limitations

The original source was sealed. The public projection redacts private working paths and does not carry that original seal. Measurements use simulation-only or otherwise limited acceptance as documented in the [source results](content/items/result/summary.json). The archived data support historical comparisons under their recorded conditions.

## Evidence

- [Archived source record](content/README.md)
- [Source revision and file-level digests](SOURCE.json)
