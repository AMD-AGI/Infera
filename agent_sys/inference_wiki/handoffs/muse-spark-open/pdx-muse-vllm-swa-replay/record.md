# Muse vLLM SWA replay and exactness boundary

**Tags** `scope:aggregated` `goal:max-tput` `kind:handoff` `stage:p` `engine:vllm` `model:muse-spark-open` `hardware:mi355x` `arch:moe` `arch:swa` `workload:agentic` `method:experiment-review` `bottleneck:capacity` `bottleneck:correctness` `method:sliding-window` `method:prefix-reuse` `method:approximate-replay`

Source ID `pdx-muse-vllm-swa-replay` is a draft-tier historical
`agentx_experiment_evidence` handoff. The [source record](content/README.md)
retains its original comparisons, measurement contexts, archive hashes and
replay script. Personal storage locators are represented by historical
archive IDs. The source's original private data store and launch adapter
are unavailable in this copy.

Use this record to assess a replay optimization after locating partial SWA cache hits. The matched C58 AB/BA trial gained 8.64% for an approximate replay candidate. Its small exactness study observed KL up to 0.025. The separate exact host-only branch had inconclusive throughput. The optional archived derivative uses INFERA_SWA_REPLAY_ON_CUT=1 and keeps diagnostics under the INFERA namespace. The patch has no new GPU verdict.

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

Renamed the replay and diagnostic modules, variables, metadata class and opt-in flags to a neutral namespace. The [archived patch](content/items/code/replaycut_full.patch) preserves the source hunks and uses the recorded historical engine stack. Check the patch against your pinned tree and rerun the stated acceptance checks before use.

- Original archived file SHA-256 `cc18a3d70855f5a4f8a53942a99fb63f011f626b750097621cf172c70d411597`
- Distributed file SHA-256 `b3aadf599c860a53059b10f625d3d25d274b39a7ed577e5efc34f86d4619272b`
