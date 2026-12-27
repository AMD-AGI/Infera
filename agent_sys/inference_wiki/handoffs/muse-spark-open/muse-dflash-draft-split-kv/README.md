# Muse DFlash draft attention split-KV kernel at larger batch sizes

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `scope:aggregated` `layout:aggregated` `model:muse-spark-open` `moe:routed` `attention:swa` `attention:full` `engine:sglang` `hardware:mi355x` `evidence:historical` `bottleneck:kernel` `stage:d` `main-kernel:draft-attention` `goal:max-tput`

**Primary evidence** [Successful source projection](content/README.md)

**Producing task** [Related Wiki task](../../../tasks/kf_kernel_optimization/README.md).

## Purpose

DFlash eight-token draft block, Muse SGLang 1020, single-MI355X graph replay. Actual sample shape uses BF16 Q and block K/V, FP8 compact prefix cache and a 2048-token sliding window.

## Run and environment

[Recorded environment](content/items/env/environment.md).

## Results

At bs 111 the recorded production time was 417–419 µs and the candidate 32–34 µs across three runs. All selected larger-batch rows measured faster.

On larger batches the BF16 P.V path improves SNR against the FP32 reference by about 2.2–2.6 dB. Switch-off is bitwise equal.

[Measured rows](content/items/result/summary.json).

## Reproduction

Use the supplied overlay and source bench.py with the serving image; retain the draft-window layout, rotated KV pools and graph-replay conditions.

Run `sh content/items/command` to check saved evidence on CPU.

## Limitations

SNR-qualified operator result; outputs are numerically different from the production FP8 P.V path. No end-to-end generation claim follows from this microbench.

## Evidence

- [Source hashes and publication selection](SOURCE.json)
- [Measured result](content/items/result/summary.json)
