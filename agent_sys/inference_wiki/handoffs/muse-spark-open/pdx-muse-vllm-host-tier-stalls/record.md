# Muse vLLM host-tier stalls, LRU and recompute

**Tags** `scope:aggregated` `goal:max-tput` `kind:handoff` `stage:p` `engine:vllm` `model:muse-spark-open` `hardware:mi355x` `arch:moe` `arch:swa` `workload:agentic` `method:experiment-review` `bottleneck:cpu` `bottleneck:capacity` `method:host-kv` `method:lru` `method:scheduling`

Source ID `pdx-muse-vllm-host-tier-stalls` is a draft-tier historical
`agentx_experiment_evidence` handoff. The [source record](content/README.md)
retains its original comparisons, measurement contexts, archive hashes and
replay script. Personal storage locators are represented by historical
archive IDs. The source's original private data store and launch adapter
are unavailable in this copy.

Use this record when significant scheduler or connector CPU time appears in a profile. It distinguishes 318.8 s of exposed GPU idle from overlapped CPU spans and records 54 LRU compactions totaling 110.6 s in the paired instrumented baseline. The exact-order LRU split removed the pause source. The small throughput change and the negative GC bundle remain within a campaign that also showed a large same-configuration recompute-storm effect.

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
