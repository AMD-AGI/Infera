# Prefill GEMM retune by padded-M buckets: 3,523 untuned exact-M shapes -> 38 gl=1 tuner rows (GLM-5.2, plan, not run)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `evidence:historical-plan` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:bucketed-padded-m` `method:gemm-tuning` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic` `main-kernel:gemm`

**Primary evidence** [Archived record](../../../tasks/gemm_retune/assets/examples/gemm-retune-prefill-bucketed/README.md)

**Producing task** [gemm_retune](../../../tasks/gemm_retune/README.md)

## Purpose

This handoff is the **prefill** half of the aiter BF16 (a16w16) GEMM retune method. It shows how to size and prepare a retune when the GEMM M dimension is the prefill chunk / extend length, i.e. arbitrary between 1 and the chunk size, so that exact-M tuning (the decode recipe) does not scale. See the measured [decode retune](../gemm-retune-decode/README.md) and the [original serving-level GEMM handoff](../aiter-gemm-retune/README.md).

## Run and environment

- [Recorded environment](../../../tasks/gemm_retune/assets/examples/gemm-retune-prefill-bucketed/items/env/environment.md)

## Results

- [Recorded result](../../../tasks/gemm_retune/assets/examples/gemm-retune-prefill-bucketed/items/result/summary.json)

## Reproduction

- [Archived command](../../../tasks/gemm_retune/assets/examples/gemm-retune-prefill-bucketed/items/command)

## Limitations

- [Watch out](../../../tasks/gemm_retune/assets/examples/gemm-retune-prefill-bucketed/items/watchout)

## Evidence

- [Primary evidence record](../../../tasks/gemm_retune/assets/examples/gemm-retune-prefill-bucketed/README.md)
- [Related archive copy 1](../../_pd-archive/assets/handbook/handoffs/gemm-retune-prefill-bucketed/README.md)
