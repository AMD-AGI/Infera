# Muse vLLM skip unused all-SWA chunked-context metadata

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `scope:aggregated` `layout:aggregated` `model:muse-spark-open` `moe:routed` `attention:swa` `attention:full` `engine:vllm` `hardware:mi355x` `evidence:historical` `goal:max-tput`

**Primary evidence** [Successful source projection](content/README.md)

**Producing task** [Related Wiki task](../../../tasks/agentx_experiment_review/README.md).

## Purpose

vLLM ROCm nightly 0.34.0rc1.dev1163+geff4de9be, MI355X, C58, official 3600 s; two concurrent servers sharing 512 GiB each; isolated all-SWA builder metadata skip on the existing host-tier preview base.

## Run and environment

[Recorded environment](content/items/env/environment.md).

## Results

Half-swapped pairs: 26,019.7→26,911.9 (+3.43%) and 26,372.2→27,704.7 (+5.05%) tok/s/GPU, mean +4.25% (27,308.3 vs 26,195.95).

Corrected test commit 2b8492d: full attention tests 129 passed, new targeted tests 4 passed. Source checks assert the zero-chunk behavior for all-SWA groups and the existing computation for full or mixed groups. All four A/B runs passed benchmark validation.

[Measured rows](content/items/result/summary.json).

## Reproduction

Apply the exact source patch for the target attention builder. Reproduce using the included pair configs and original session script on a compatible allocation, with the same host-tier budget.

Run `sh content/items/command` to check saved evidence on CPU.

## Limitations

Source has two official pairs only; raw host-site result files were referenced externally by the original log. Reproduce at the documented budget before transferring to another serving layout.

## Evidence

- [Source hashes and publication selection](SOURCE.json)
- [Measured result](content/items/result/summary.json)
