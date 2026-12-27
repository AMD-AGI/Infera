# Muse BF16 VERIFY GEMM live-shape tuned table

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `scope:aggregated` `layout:aggregated` `model:muse-spark-open` `moe:routed` `attention:swa` `attention:full` `engine:sglang` `hardware:mi355x` `evidence:historical` `bottleneck:kernel` `stage:d` `main-kernel:bf16-gemm` `goal:max-tput`

**Primary evidence** [Successful source projection](content/README.md)

**Producing task** [Related Wiki task](../../../tasks/gemm_retune/README.md).

## Purpose

BF16 Muse VERIFY GEMM shape rows M416–1024 with real served dimensions in the 1020 SGLang image, MI355X graph replay.

## Run and environment

[Recorded environment](content/items/env/environment.md).

## Results

All 48 tested tuned shapes were faster in the source (0.61–0.96x per call). The selected result rows contain only cases meeting the FP32 reference gate.

Source checked FP32 GEMM output errors; both kernels use BF16 rounding, with matching reference error and no nonfinite outputs.

[Measured rows](content/items/result/summary.json).

## Reproduction

Mount the three source table overlays as specified in launch.json inside the serving image. Check actual lookup engagement and run the source graph-replay shape tests.

Run `sh content/items/command` to check saved evidence on CPU.

## Limitations

Per-call tuned GEMM evidence only. The shape table is hardware/build-specific. Actual dispatch engagement and serving contribution need separate measurement.

## Evidence

- [Source hashes and publication selection](SOURCE.json)
- [Measured result](content/items/result/summary.json)
