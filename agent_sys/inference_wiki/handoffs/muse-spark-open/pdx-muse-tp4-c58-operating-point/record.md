# Muse SGLang cache recovery moves the concurrency knee

**Tags** `scope:aggregated` `goal:max-tput` `kind:handoff` `stage:p` `engine:sglang` `model:muse-spark-open` `hardware:mi355x` `arch:moe` `arch:swa` `workload:agentic` `method:experiment-review` `bottleneck:capacity` `bottleneck:scheduling` `method:concurrency-sweep` `method:fooww` `method:prefix-reuse`

Source ID `pdx-muse-tp4-c58-operating-point` is a draft-tier historical
`agentx_experiment_evidence` handoff. The [source record](content/README.md)
retains its original comparisons, measurement contexts, archive hashes and
replay script. Personal storage locators are represented by historical
archive IDs. The source's original private data store and launch adapter
are unavailable in this copy.

Use this record when higher concurrency loses throughput because the live prefix set changes. The retained cache-off comparison, short fixed-C56 FOOWW screen and later C56/C58 operating-point measurements have distinct durations and controls. The C60 SPF drop carries request-age and context-mix evidence. The source keeps that starvation explanation at inference strength.

Use the [summary](content/items/result/summary.json) and
[environment](content/items/env/environment.md) to apply the evidence at
its recorded scope. From `content/`, run `./items/command` in a Python
environment with `jsonschema` to recompute the archived comparisons.
The [publication seal](manifest.yaml) and [verdicts](validation.yaml)
validate the public record with the
[original experiment-review package](../../../tasks/agentx_experiment_review/README.md).
The validator results cover structure, replay identity and arithmetic.
The [aggregated evidence walkthrough](../../by-model/muse-spark-open/README.md)
connects this experiment to the campaign decisions and the PD transfer checks.
