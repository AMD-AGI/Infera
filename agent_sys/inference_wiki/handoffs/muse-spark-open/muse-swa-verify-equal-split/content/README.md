# Muse SWA VERIFY persistent equal-split kernel

## Purpose

Muse SWA VERIFY path, 16 Q / 2 KV heads, served 2048 window, SGLang 1020 on MI355X.

## Tree position

Original independent operator or diagnostic packup from the Muse experiment workspace.

## Propose reason

Use a measured control and candidate at the specified input and serving environment. The retained result addresses the scoped bottleneck.

## How to run

Use the supplied overlay, launch config and swa_bench.py with the recorded image. Run the source numerical checks before evaluating kernel timing.

Run `sh items/command` from this content directory to verify selected projection hashes and arithmetic on CPU.

## Result

At bs 112 the kernel time was 67.2 to 45.3 µs including reduce. The source activates the faster candidate only for bs ≥64.

Correctness evidence: All 36 source numerical cases passed the FP32-reference SNR gate; candidate minus incumbent ranged from -0.109 to +0.219 dB. Thirty repeats for each size were deterministic.

[Measured rows](items/result/summary.json).

## Environment

[Source measurement environment](items/env/environment.md).

## Watch out

The host gate retains the incumbent for smaller batches and other paths. These are operator timings.

## Feed back

Reuse the measured operating conditions and recorded output checks when applying the method to another workload.

## Sources

[Source file hashes and selection](../SOURCE.json).
