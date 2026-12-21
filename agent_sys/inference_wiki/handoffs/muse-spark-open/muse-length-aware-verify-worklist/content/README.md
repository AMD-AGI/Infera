# Muse VERIFY full attention device-planned equal-split worklist

## Purpose

SGLang 1020 serving image; Muse TP8 full-attention VERIFY, skewed full-context KV lengths and served batch sizes, one GPU graph replay.

## Tree position

Original independent operator or diagnostic packup from the Muse experiment workspace.

## Propose reason

Use a measured control and candidate at the specified input and serving environment. The retained result addresses the scoped bottleneck.

## How to run

Use the supplied overlay and launch configuration inside the recorded SGLang image; run the source's original worklist kernel comparison with served KV lengths.

Run `sh items/command` from this content directory to verify selected projection hashes and arithmetic on CPU.

## Result

Mass-weighted served C96 shapes: 1.033 to 0.717 ms per call (0.694x). The selected individually faster rows retain their correctness outcomes.

Correctness evidence: The source recorded finite results on all tested cases, SNR within 0.34 dB of the incumbent, and finite unchanged poisoned-scratch output.

[Measured rows](items/result/summary.json).

## Environment

[Source measurement environment](items/env/environment.md).

## Watch out

Kernel benchmark only. The switch gates batches below 24 to the incumbent. Serving speed depends on actual dispatch and sufficient per-layer index range.

## Feed back

Reuse the measured operating conditions and recorded output checks when applying the method to another workload.

## Sources

[Source file hashes and selection](../SOURCE.json).
