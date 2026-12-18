# Muse TP8 capacity knee and parallel layout alternatives

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `main_propose:e2e` `arch:moe` `attention:full` `attention:swa` `bottleneck:capacity` `engine:sglang` `evidence:bundled-packup` `evidence:historical` `goal:max-tput` `hardware:mi355x` `layout:aggregated` `method:sweep` `model:muse-spark-open` `moe:routed` `scope:aggregated` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](content/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

Measure the aggregate TP8 capacity knee and compare deployment alternatives.

## Run and environment

[Recorded environment](content/items/env/environment.md) records the 1020 image, model and eight-GPU deployment.

## Results

The C96 operating point was 36,764.58 tok/s/GPU (two runs); C112 was flat to negative. Higher-concurrency short screens and PP/DCP alternatives have distinct boundaries.

[Original measurements and comparison boundaries](content/items/result/summary.json)

## Reproduction

Run `sh content/items/command` from this handoff with Python and jsonschema. The replay checks the retained statement, arithmetic and source references on CPU. The original deployment inputs remain scoped to the source record.

Relevant Task: [serving-experiment](../../../tasks/serving-experiment/README.md), [agentx_experiment_review](../../../tasks/agentx_experiment_review/README.md).

## Limitations

The original source was sealed. The public projection redacts private working paths and does not carry that original seal. Measurements use simulation-only or otherwise limited acceptance as documented in the [source results](content/items/result/summary.json). The archived data support historical comparisons under their recorded conditions.

## Evidence

- [Archived source record](content/README.md)
- [Source revision and file-level digests](SOURCE.json)
