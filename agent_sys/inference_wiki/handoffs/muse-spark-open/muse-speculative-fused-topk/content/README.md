# Muse exact sparse fused top-k for speculative VERIFY

## Purpose

Muse DFlash/DSpark sampling VERIFY sparse top-k path, FP32 logits, MI355X SGLang 1020 image.

## Tree position

Original independent operator or diagnostic packup from the Muse experiment workspace.

## Propose reason

Use a measured control and candidate at the specified input and serving environment. The retained result addresses the scoped bottleneck.

## How to run

Use the source overlay and supplied launch config, then compare target probabilities and sampling outputs under fixed random inputs before timing.

Run `sh items/command` from this content directory to verify selected projection hashes and arithmetic on CPU.

## Result

Source eager-event measurements at bs112 (896 rows) are 1.870→0.550 ms, with faster results also at bs8, 30 and 128.

Correctness evidence: The source reports bitwise equality of target probabilities and chain speculative sampling outputs on 15 tested settings.

[Measured rows](items/result/summary.json).

## Environment

[Source measurement environment](items/env/environment.md).

## Watch out

Scoped top-k call measurements; end-to-end throughput attribution remains outside the measured micro target.

## Feed back

Reuse the measured operating conditions and recorded output checks when applying the method to another workload.

## Sources

[Source file hashes and selection](../SOURCE.json).
