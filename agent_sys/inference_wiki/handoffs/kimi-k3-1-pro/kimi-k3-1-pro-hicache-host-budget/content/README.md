# Kimi-K3.1 host-state allocation bring-up

Recorded historical evidence; no additional experiments were run during publication.

## Result

Host mamba ratio 10 failed hipHostMalloc when configured host pools exceeded GTT. Reducing SGLANG_HICACHE_MAMBA_HOST_RATIO to 8 allowed healthy startup and a successful chat smoke. Full AgentX score unavailable after preemption during warmup.

[Structured result](items/result/summary.json)

## Environment

Kimi-K3.1-Pro on MI355X, SGLang image dev-kimi-k31-pro-mi35x and DFlash2 reference recipe. TP8/DCP8, C56 attempted; host GTT resource budget lower than recipe.

## Reproduce

Inventory actual host GTT and sum all per-rank target, indexer and mamba host pools before startup. Use the recorded reduced host mamba ratio for the measured budget. Verify healthy startup and native chat smoke; benchmark only after an authorized complete scoring window.

## Limitations

Startup-only function, not measured E2E gain or fully qualified serving accuracy. No valid scored run completed.

## Evidence

- [host-budget-bringup.txt](items/result/source/host-budget-bringup.txt)

[Source manifest](../SOURCE.json)
