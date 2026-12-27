# Muse VERIFY full attention device-planned equal-split worklist

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `scope:aggregated` `layout:aggregated` `model:muse-spark-open` `moe:routed` `attention:swa` `attention:full` `engine:sglang` `hardware:mi355x` `evidence:historical` `bottleneck:kernel` `stage:d` `main-kernel:full-attention` `goal:max-tput`

**Primary evidence** [Successful source projection](content/README.md)

**Producing task** [Related Wiki task](../../../tasks/kf_kernel_optimization/README.md).

## Purpose

SGLang 1020 serving image; Muse TP8 full-attention VERIFY, skewed full-context KV lengths and served batch sizes, one GPU graph replay.

## Run and environment

[Recorded environment](content/items/env/environment.md).

## Results

Mass-weighted served C96 shapes: 1.033 to 0.717 ms per call (0.694x). The selected individually faster rows retain their correctness outcomes.

The source recorded finite results on all tested cases, SNR within 0.34 dB of the incumbent, and finite unchanged poisoned-scratch output.

[Measured rows](content/items/result/summary.json).

## Reproduction

Use the supplied overlay and launch configuration inside the recorded SGLang image; run the source's original worklist kernel comparison with served KV lengths.

Run `sh content/items/command` to check saved evidence on CPU.

## Limitations

Kernel benchmark only. The switch gates batches below 24 to the incumbent. Serving speed depends on actual dispatch and sufficient per-layer index range.

## Evidence

- [Source hashes and publication selection](SOURCE.json)
- [Measured result](content/items/result/summary.json)
