# Muse vLLM transfer and phase milestones

**Tags** `scope:aggregated` `goal:max-tput` `kind:handoff` `stage:p` `engine:vllm` `model:muse-spark-open` `hardware:mi355x` `arch:moe` `arch:swa` `workload:agentic` `method:experiment-review` `bottleneck:capacity` `method:host-kv` `method:comparability`

Source ID `pdx-case-muse-agentx-vllm` is a draft-tier historical
`agentx_experiment_evidence` handoff. The [source record](content/README.md)
retains its original comparisons, measurement contexts, archive hashes and
replay script. Personal storage locators are represented by historical
archive IDs. The source's original private data store and launch adapter
are unavailable in this copy.

Use this case to establish which target the vLLM port had reached. Host CPU KV raised the C58 rate from 7,901.0 to 45,529.0 tok/s/GPU in a directional comparison using opposite GPU halves. The scoped-exact r28 milestone reached 51,516.7, while a separately measured approximate phase reached 54,003.67. The cross-node, cross-correctness comparison records progress through the campaign.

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
