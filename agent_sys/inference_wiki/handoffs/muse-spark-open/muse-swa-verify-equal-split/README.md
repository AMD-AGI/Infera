# Muse SWA VERIFY persistent equal-split kernel

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `scope:aggregated` `layout:aggregated` `model:muse-spark-open` `moe:routed` `attention:swa` `attention:full` `engine:sglang` `hardware:mi355x` `evidence:historical` `bottleneck:kernel` `stage:d` `main-kernel:swa-verify` `goal:max-tput`

**Primary evidence** [Successful source projection](content/README.md)

**Producing task** [Related Wiki task](../../../tasks/kf_kernel_optimization/README.md).

## Purpose

Muse SWA VERIFY path, 16 Q / 2 KV heads, served 2048 window, SGLang 1020 on MI355X.

## Run and environment

[Recorded environment](content/items/env/environment.md).

## Results

At bs 112 the kernel time was 67.2 to 45.3 µs including reduce. The source activates the faster candidate only for bs ≥64.

All 36 source numerical cases passed the FP32-reference SNR gate; candidate minus incumbent ranged from -0.109 to +0.219 dB. Thirty repeats for each size were deterministic.

[Measured rows](content/items/result/summary.json).

## Reproduction

Use the supplied overlay, launch config and swa_bench.py with the recorded image. Run the source numerical checks before evaluating kernel timing.

Run `sh content/items/command` to check saved evidence on CPU.

## Limitations

The host gate retains the incumbent for smaller batches and other paths. These are operator timings.

## Evidence

- [Source hashes and publication selection](SOURCE.json)
- [Measured result](content/items/result/summary.json)
