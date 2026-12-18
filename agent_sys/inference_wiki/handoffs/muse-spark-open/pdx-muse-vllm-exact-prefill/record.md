# Muse vLLM prefill batch cap and host metadata

**Tags** `scope:aggregated` `goal:max-tput` `kind:handoff` `stage:p` `engine:vllm` `model:muse-spark-open` `hardware:mi355x` `arch:moe` `arch:swa` `workload:agentic` `method:experiment-review` `bottleneck:cpu` `bottleneck:kernel` `method:chunk-size` `method:host-metadata` `method:aiter`

Source ID `pdx-muse-vllm-exact-prefill` is a draft-tier historical
`agentx_experiment_evidence` handoff. The [source record](content/README.md)
retains its original comparisons, measurement contexts, archive hashes and
replay script. Personal storage locators are represented by historical
archive IDs. The source's original private data store and launch adapter
are unavailable in this copy.

Use this record when overlapped profiling still shows host extraction of sequence lengths on the prefill path. It preserves the rejected large-cap trial, the 8,192-cap controls and the r28 AITER metadata change. The matched C58 r28 comparison gained 8.53% with one candidate. The patch tests establish a scoped exactness boundary. Enable the archived derivative with INFERA_EXT_HOSTFIX=1 after checking its base and the active all-SWA builder.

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

## Patch provenance

Normalized the two diff headers to the vLLM checkout root and renamed the opt-in flag to INFERA_EXT_HOSTFIX. The [archived patch](content/items/code/exthost.diff) preserves the source hunks and uses the recorded historical engine stack. Check the patch against your pinned tree and rerun the stated acceptance checks before use.

- Original archived file SHA-256 `2c92bf5855d6cef626e6aded1d1737ac189f6ea6234eb4d2a53bfe6887f3ed25`
- Distributed file SHA-256 `128a97b804e3e1ac1add3a45aec58c81cce65c9569ba41b89d230f1d0e8bfcbf`
