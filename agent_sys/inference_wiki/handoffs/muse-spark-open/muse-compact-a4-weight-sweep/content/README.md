# Muse compact-A4 MoE grouped expert weight sweep

## Purpose

SGLang 1020 Muse VERIFY compact-A4 MXFP4 MoE, MI355X graph replay, served per-layer expert-routing histograms.

## Tree position

Original independent operator or diagnostic packup from the Muse experiment workspace.

## Propose reason

Use a measured control and candidate at the specified input and serving environment. The retained result addresses the scoped bottleneck.

## How to run

Apply the single-file candidate overlay using the recorded launch configuration; reproduce with served routing and the source graph benchmark.

Run `sh items/command` from this content directory to verify selected projection hashes and arithmetic on CPU.

## Result

Source aggregate busiest-rank results: M320 150→141 µs; M512 192→173; M704 213→184; M896 244→201. The raw selected rows preserve individual layer/rank observations.

Correctness evidence: The selected rows have bitwise-identical local expert slot outputs and zero nonfinite results.

[Measured rows](items/result/summary.json).

## Environment

[Source measurement environment](items/env/environment.md).

## Watch out

Random activation/weight values in the microbench. Keep the incumbent below the measured gated M range. Kernel-scope performance.

## Feed back

Reuse the measured operating conditions and recorded output checks when applying the method to another workload.

## Sources

[Source file hashes and selection](../SOURCE.json).
