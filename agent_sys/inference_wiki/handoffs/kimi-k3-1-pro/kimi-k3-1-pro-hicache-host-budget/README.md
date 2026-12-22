# Kimi-K3.1 host-state allocation bring-up

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:kda` `attention:mla` `bottleneck:capacity` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:aggregated` `main_propose:auxiliary` `method:cache` `model:kimi-k3-1-pro` `moe:routed` `scope:aggregated` `stage:all`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-smoke/README.md).

## Purpose

Kimi-K3.1 host-state allocation bring-up.

## Run and environment

Kimi-K3.1-Pro on MI355X, SGLang image dev-kimi-k31-pro-mi35x and DFlash2 reference recipe. TP8/DCP8, C56 attempted; host GTT resource budget lower than recipe.

## Results

Host mamba ratio 10 failed hipHostMalloc when configured host pools exceeded GTT. Reducing SGLANG_HICACHE_MAMBA_HOST_RATIO to 8 allowed healthy startup and a successful chat smoke. Full AgentX score unavailable after preemption during warmup.

[Structured evidence](content/items/result/summary.json).

## Reproduction

Inventory actual host GTT and sum all per-rank target, indexer and mamba host pools before startup. Use the recorded reduced host mamba ratio for the measured budget. Verify healthy startup and native chat smoke; benchmark only after an authorized complete scoring window.

## Limitations

Startup-only function, not measured E2E gain or fully qualified serving accuracy. No valid scored run completed.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/host-budget-bringup.txt)
