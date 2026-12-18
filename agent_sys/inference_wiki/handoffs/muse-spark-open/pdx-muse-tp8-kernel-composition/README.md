# Muse TP8 VERIFY and EXTEND kernel composition across baselines

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `main_propose:e2e` `arch:moe` `attention:full` `attention:swa` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `evidence:historical` `goal:max-tput` `hardware:mi355x` `layout:aggregated` `method:profiling` `model:muse-spark-open` `moe:routed` `scope:aggregated` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](content/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

Compare kernel changes on the aggregate TP8 execution path and quantify the deployment effect.

## Run and environment

[Recorded environment](content/items/env/environment.md) records the 1020 image, model and eight-GPU deployment.

## Results

The source records length-aware VERIFY (+2.74%), EXTEND single split (+2.43%) and a later JRP stack (+1.83%) in separate comparisons. Read the source comparison scopes before attributing independent gains.

[Original measurements and comparison boundaries](content/items/result/summary.json)

## Reproduction

Run `sh content/items/command` from this handoff with Python and jsonschema. The replay checks the retained statement, arithmetic and source references on CPU. The original deployment inputs remain scoped to the source record.

Relevant Task: [kernel_profiling](../../../tasks/kernel_profiling/README.md), [kf_kernel_optimization](../../../tasks/kf_kernel_optimization/README.md), [agentx_experiment_review](../../../tasks/agentx_experiment_review/README.md).

## Limitations

The original source was sealed. The public projection redacts private working paths and does not carry that original seal. Measurements use simulation-only or otherwise limited acceptance as documented in the [source results](content/items/result/summary.json). The archived data support historical comparisons under their recorded conditions.

## Evidence

- [Archived source record](content/README.md)
- [Source revision and file-level digests](SOURCE.json)
