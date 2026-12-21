# Muse DFlash draft attention split-KV kernel at larger batch sizes

## Purpose

DFlash eight-token draft block, Muse SGLang 1020, single-MI355X graph replay. Actual sample shape uses BF16 Q and block K/V, FP8 compact prefix cache and a 2048-token sliding window.

## Tree position

Original independent operator or diagnostic packup from the Muse experiment workspace.

## Propose reason

Use a measured control and candidate at the specified input and serving environment. The retained result addresses the scoped bottleneck.

## How to run

Use the supplied overlay and source bench.py with the serving image; retain the draft-window layout, rotated KV pools and graph-replay conditions.

Run `sh items/command` from this content directory to verify selected projection hashes and arithmetic on CPU.

## Result

At bs 111 the recorded production time was 417–419 µs and the candidate 32–34 µs across three runs. All selected larger-batch rows measured faster.

Correctness evidence: On larger batches the BF16 P.V path improves SNR against the FP32 reference by about 2.2–2.6 dB. Switch-off is bitwise equal.

[Measured rows](items/result/summary.json).

## Environment

[Source measurement environment](items/env/environment.md).

## Watch out

SNR-qualified operator result; outputs are numerically different from the production FP8 P.V path. No end-to-end generation claim follows from this microbench.

## Feed back

Reuse the measured operating conditions and recorded output checks when applying the method to another workload.

## Sources

[Source file hashes and selection](../SOURCE.json).
