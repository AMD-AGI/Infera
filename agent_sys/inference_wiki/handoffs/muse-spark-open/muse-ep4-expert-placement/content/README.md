# Muse static EP4 expert permutation reduces measured peer wait

## Purpose

1106 SGLang Muse TP4/EP4, static permutation on the 60 MXFP4 layers. Independent four-rank emulation and scoped server profile.

## Tree position

Original independent operator or diagnostic packup from the Muse experiment workspace.

## Propose reason

Use a measured control and candidate at the specified input and serving environment. The retained result addresses the scoped bottleneck.

## How to run

Use the supplied overlay, actual permutation and test_epperm_ep4.py in the pinned serving image. Apply the permutation only to the MXFP4 layers and verify engagement.

Run `sh items/command` from this content directory to verify selected projection hashes and arithmetic on CPU.

The archived GPU launcher `items/code/source/run_ep.sh` requires the original staged job scripts and experiment kit. Set `KF2_JOB_DIR`, `KF2_KIT_DIR`, and `KF2_RUNTIME_DIR` to authorized absolute paths, `KF2_UID` and `KF2_RD` to an assigned GPU identifier/render device, and `KF2_END` to the approved allocation deadline. `OWNER_TAG` optionally configures its container name prefix.

## Result

Bounded server profile measured peer wait 1.39→0.72 ms/step and peer spread 43.9→23.2 µs/layer. These are measured profile targets.

Correctness evidence: The loader mapping agreed on four ranks; per-token/per-slot results bitwise in eager and graph mode at M112/208. BF16 finalized relative max difference 0.0031–0.0040 due to different summation grouping.

[Measured rows](items/result/summary.json).

## Environment

[Source measurement environment](items/env/environment.md).

## Watch out

Validated operator/profile scope. Full serving throughput requires its own accepted benchmark and output scope.

## Feed back

Reuse the measured operating conditions and recorded output checks when applying the method to another workload.

## Sources

[Source file hashes and selection](../SOURCE.json).
