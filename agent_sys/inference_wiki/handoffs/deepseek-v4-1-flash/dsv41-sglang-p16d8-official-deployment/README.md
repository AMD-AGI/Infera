# DeepSeek-V4.1 SGLang P16D8 measured deployment point

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `engine:sglang` `hardware:mi355x` `scope:di` `layout:pd-disaggregated` `goal:max-tput` `stage:all` `bottleneck:capacity` `method:deployment` `method:sweep` `deployment:cross-node`

**Primary evidence** [Selected source projection](content/README.md)

**Producing task** [Related Wiki Task](../../../tasks/serving-experiment/README.md)

## Purpose

Run an explicit multi-node P:D topology and record a usable source-contract-scored operating point.

## Run and environment

2026-11-28, three MI355X x8 nodes, P16D8, C1536, 3600-second official source benchmark; SGLang v0.5.23-rocm10-mi35x-20261111, cross-node Mooncake. All engines ran with `SGLANG_SIMULATE_ACC_LEN=3.51`, `SGLANG_SIMULATE_ACC_METHOD=match-expected` and `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`, the source's InferenceX contract setting (simulated DSpark acceptance 3.51).

[Recorded environment](content/items/env/environment.md).

## Results

The source s6 P16D8 official C1536 benchmark completed with the source score contract passing, 223,694.9 tok/s/GPU on 24 GPUs. This is a simulated-acceptance contract score (simulated DSpark acceptance 3.51 on all engines). Source records transfer error bursts and 72 error records out of 173,553, so preserve the exact historical contract boundary. The experiment exercised the 3-node role split and confirmed a useful operating point on its own topology; it does not establish an improvement over single-node layouts or an independently qualified native output score.

[Selected measured data](content/items/result/summary.json).

## Reproduction

Construct a 16-GPU prefill / 8-GPU decode deployment using the recorded engine and transport requirements. Start every engine with `SGLANG_SIMULATE_ACC_LEN=3.51 SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token` to reproduce the simulated-acceptance score contract; a run without them uses native acceptance, a different contract. Preserve the source resource-safe graph sizing and cross-node RDMA checks, set C1536, run actual 3600-second scoring and retain per-leg occupancy, transfer-error accounting and explicit native quality. Use the canonical serving Task to allocate roles and record configuration.

## Limitations

The original benchmark used its historical score contract; the retained source does not establish a separate native output gate for this exact arm. Other layouts and load points differ. Use this successful execution as a deployment/diagnostic example, not a throughput ranking.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
