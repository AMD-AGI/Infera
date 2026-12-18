# Muse SGLang prefill pipeline stalls and separate collapse

**Tags** `scope:aggregated` `goal:max-tput` `kind:handoff` `stage:p` `engine:sglang` `model:muse-spark-open` `hardware:mi355x` `arch:moe` `arch:swa` `workload:agentic` `method:experiment-review` `bottleneck:communication` `bottleneck:scheduling` `method:profiling` `method:ulysses` `method:chunk-size`

Source ID `pdx-muse-tp4-prefill-pipeline` is a draft-tier historical
`agentx_experiment_evidence` handoff. The [source record](content/README.md)
retains its original comparisons, measurement contexts, archive hashes and
replay script. Personal storage locators are represented by historical
archive IDs. The source's original private data store and launch adapter
are unavailable in this copy.

Use this record to distinguish an hour-scale pipeline stall from a lower scored request mix. The single same-node 18,432 switch-off pair recovered from 31,457.88 to 57,346.01 tok/s/GPU and removed all long scored gaps. A later pipeline-off base-chunk run still fell to 47,793.43 tok/s/GPU with low input length and no comparable gap. The original disposition calls for a replicated 16k control before changing the launch policy.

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
