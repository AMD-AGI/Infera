# Muse host radix cache insert walk with key offsets

## Purpose

Muse served Python UnifiedTreeCore, SGLang 1020; CPU host-side deep-conversation cache insert walk.

## Tree position

Original independent operator or diagnostic packup from the Muse experiment workspace.

## Propose reason

Use a measured control and candidate at the specified input and serving environment. The retained result addresses the scoped bottleneck.

## How to run

Use supplied overlay, ckpt_micro.py and equiv_test.py in serving image; run CPU lockstep equivalence before timings.

Run `sh items/command` from this content directory to verify selected projection hashes and arithmetic on CPU.

## Result

At 474,480 prefix tokens and depth 199, insert time fell 18.08→2.32 ms; whole checkpoint 19.15→6.22 ms. Six selected positive turn measurements preserve scaling.

Correctness evidence: The source compared 1500 seeded operations per tested page-size config, with identical insert results, cache actions, canonical tree snapshots and allocator availability.

[Measured rows](items/result/summary.json).

## Environment

[Source measurement environment](items/env/environment.md).

## Watch out

Page 1 and page 16 FULL+SWA scope. Bigram path is outside the exercised correctness scope. CPU-stage effects only.

## Feed back

Reuse the measured operating conditions and recorded output checks when applying the method to another workload.

## Sources

[Source file hashes and selection](../SOURCE.json).
