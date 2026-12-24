# Muse static EP4 expert permutation reduces measured peer wait

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `scope:aggregated` `layout:aggregated` `model:muse-spark-open` `moe:routed` `attention:swa` `attention:full` `engine:sglang` `hardware:mi355x` `evidence:historical` `bottleneck:kernel` `stage:d` `main-kernel:routed-moe` `goal:max-tput`

**Primary evidence** [Successful source projection](content/README.md)

**Producing task** [Related Wiki task](../../../tasks/kernel_profiling/README.md).

## Purpose

1106 SGLang Muse TP4/EP4, static permutation on the 60 MXFP4 layers. Independent four-rank emulation and scoped server profile.

## Run and environment

[Recorded environment](content/items/env/environment.md).

## Results

Bounded server profile measured peer wait 1.39→0.72 ms/step and peer spread 43.9→23.2 µs/layer. These are measured profile targets.

The loader mapping agreed on four ranks; per-token/per-slot results bitwise in eager and graph mode at M112/208. BF16 finalized relative max difference 0.0031–0.0040 due to different summation grouping.

[Measured rows](content/items/result/summary.json).

## Reproduction

Use the supplied overlay, actual permutation and test_epperm_ep4.py in the pinned serving image. Apply the permutation only to the MXFP4 layers and verify engagement.

Run `sh content/items/command` to check saved evidence on CPU.

## Limitations

Validated operator/profile scope. Full serving throughput requires its own accepted benchmark and output scope.

## Evidence

- [Source hashes and publication selection](SOURCE.json)
- [Measured result](content/items/result/summary.json)
