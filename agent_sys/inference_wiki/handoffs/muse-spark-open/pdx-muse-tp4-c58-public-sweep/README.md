# Muse accepted public C58 recipe bundle

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `scope:aggregated` `layout:aggregated` `model:muse-spark-open` `moe:routed` `attention:swa` `attention:full` `engine:sglang` `hardware:mi355x` `goal:max-tput` `method:concurrency-sweep` `evidence:historical`

**Primary evidence** [Qualified public comparison](content/README.md)

**Producing task** [AgentX experiment review](../../../tasks/agentx_experiment_review/README.md).

## Purpose

Document the accepted C58 public recipe bundle and its throughput operating point.

## Run and environment

Pinned SGLang 1106 model/image, MI355X TP4/EP4 and same published AgentX dataset. C40 and C58 are distinct official workflow runs.

## Results

48,417.83903→57,685.76332 tok/s/GPU (+19.14%). Both public workflow runs concluded SUCCESS and the C58 recipe PR #5193 merged.

## Reproduction

Run `sh content/items/command` to verify archived comparison arithmetic and use the merged InferenceX public recipe for a fresh benchmark.

## Limitations

Measured combined recipe and concurrency point, with the same declared official workflow gate and one common invalid adapter response in each raw row. Interpret the result within its throughput/interactivity contract.

## Evidence

- [Public qualification status](content/items/result/public-qualification.json)
- [Selected source rows](content/items/result/raw/)
- [Source hashes](SOURCE.json)
- [Merged InferenceX PR](https://github.com/SemiAnalysisAI/InferenceX/pull/5193)
