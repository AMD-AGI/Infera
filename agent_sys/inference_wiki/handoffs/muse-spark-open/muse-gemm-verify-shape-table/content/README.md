# Muse BF16 VERIFY GEMM live-shape tuned table

## Purpose

BF16 Muse VERIFY GEMM shape rows M416–1024 with real served dimensions in the 1020 SGLang image, MI355X graph replay.

## Tree position

Original independent operator or diagnostic packup from the Muse experiment workspace.

## Propose reason

Use a measured control and candidate at the specified input and serving environment. The retained result addresses the scoped bottleneck.

## How to run

Mount the three source table overlays as specified in launch.json inside the serving image. Check actual lookup engagement and run the source graph-replay shape tests.

Run `sh items/command` from this content directory to verify selected projection hashes and arithmetic on CPU.

## Result

All 48 tested tuned shapes were faster in the source (0.61–0.96x per call). The selected result rows contain only cases meeting the FP32 reference gate.

Correctness evidence: Source checked FP32 GEMM output errors; both kernels use BF16 rounding, with matching reference error and no nonfinite outputs.

[Measured rows](items/result/summary.json).

## Environment

[Source measurement environment](items/env/environment.md).

## Watch out

Per-call tuned GEMM evidence only. The shape table is hardware/build-specific. Actual dispatch engagement and serving contribution need separate measurement.

## Feed back

Reuse the measured operating conditions and recorded output checks when applying the method to another workload.

## Sources

[Source file hashes and selection](../SOURCE.json).
