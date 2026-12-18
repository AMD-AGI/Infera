# DSv4.1-Flash PD decode GEMM retune on SGLang 1.0 nightly (aiter Triton MXFP8 W32X32 tiles, MI355X): no step gain, REJECTED

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `attention:csa2` `attention:swa` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `evidence:historical` `goal:max-tput` `hardware:mi355x` `method:gemm` `method:gemm-tuning` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:d`

**Primary evidence** [Archived record](../../../tasks/gemm_retune/assets/examples/dsv41-gemm-retune-nightly/README.md)

**Producing task** [gemm_retune](../../../tasks/gemm_retune/README.md)

## Purpose

Spec and bars, quoted from the source: - Mission (user), `spec/mission.md` line 45: "Target 2x per op inside the shape range". Lines 14-15: "TARGET (user 2026-12-03): decode step -30%+ ...". - Local decision rule used in the run (`results/local/vs_before.md` header, per part 2 README): "a tile win counts if >= 1.1x vs the shipped tile; otherwise the op goes to KernelForge (KF)". - KB hand-off bar (memory, 11-27): a per-op gain < 1.5x is not sent to an e2e A/B.

## Run and environment

- [Recorded environment](../../../tasks/gemm_retune/assets/examples/dsv41-gemm-retune-nightly/items/env/environment.md)

## Results

- [Recorded result](../../../tasks/gemm_retune/assets/examples/dsv41-gemm-retune-nightly/items/result/summary.json)

## Reproduction

- [Archived command](../../../tasks/gemm_retune/assets/examples/dsv41-gemm-retune-nightly/items/command)

## Limitations

## Evidence

- [Primary evidence record](../../../tasks/gemm_retune/assets/examples/dsv41-gemm-retune-nightly/README.md)
