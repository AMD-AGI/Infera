# Muse exact sparse fused top-k for speculative VERIFY

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `scope:aggregated` `layout:aggregated` `model:muse-spark-open` `moe:routed` `attention:swa` `attention:full` `engine:sglang` `hardware:mi355x` `evidence:historical` `bottleneck:kernel` `stage:d` `main-kernel:top-k` `goal:max-tput`

**Primary evidence** [Successful source projection](content/README.md)

**Producing task** [Related Wiki task](../../../tasks/kf_kernel_optimization/README.md).

## Purpose

Muse DFlash/DSpark sampling VERIFY sparse top-k path, FP32 logits, MI355X SGLang 1020 image.

## Run and environment

[Recorded environment](content/items/env/environment.md).

## Results

Source eager-event measurements at bs112 (896 rows) are 1.870→0.550 ms, with faster results also at bs8, 30 and 128.

The source reports bitwise equality of target probabilities and chain speculative sampling outputs on 15 tested settings.

[Measured rows](content/items/result/summary.json).

## Reproduction

Use the source overlay and supplied launch config, then compare target probabilities and sampling outputs under fixed random inputs before timing.

Run `sh content/items/command` to check saved evidence on CPU.

## Limitations

Scoped top-k call measurements; end-to-end throughput attribution remains outside the measured micro target.

## Evidence

- [Source hashes and publication selection](SOURCE.json)
- [Measured result](content/items/result/summary.json)
