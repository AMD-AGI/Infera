# Muse compact-A4 MoE grouped expert weight sweep

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `scope:aggregated` `layout:aggregated` `model:muse-spark-open` `moe:routed` `attention:swa` `attention:full` `engine:sglang` `hardware:mi355x` `evidence:historical` `bottleneck:kernel` `stage:d` `main-kernel:routed-moe` `goal:max-tput`

**Primary evidence** [Successful source projection](content/README.md)

**Producing task** [Related Wiki task](../../../tasks/kf_kernel_optimization/README.md).

## Purpose

SGLang 1020 Muse VERIFY compact-A4 MXFP4 MoE, MI355X graph replay, served per-layer expert-routing histograms.

## Run and environment

[Recorded environment](content/items/env/environment.md).

## Results

Source aggregate busiest-rank results: M320 150→141 µs; M512 192→173; M704 213→184; M896 244→201. The raw selected rows preserve individual layer/rank observations.

The selected rows have bitwise-identical local expert slot outputs and zero nonfinite results.

[Measured rows](content/items/result/summary.json).

## Reproduction

Apply the single-file candidate overlay using the recorded launch configuration; reproduce with served routing and the source graph benchmark.

Run `sh content/items/command` to check saved evidence on CPU.

## Limitations

Random activation/weight values in the microbench. Keep the incumbent below the measured gated M range. Kernel-scope performance.

## Evidence

- [Source hashes and publication selection](SOURCE.json)
- [Measured result](content/items/result/summary.json)
