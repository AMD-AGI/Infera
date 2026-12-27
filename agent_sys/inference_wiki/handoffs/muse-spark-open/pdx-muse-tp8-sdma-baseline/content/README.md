# Muse TP8 SDMA setting removes observed VERIFY slow mode

## Purpose

Muse TP8 C96, SGLang 1020, same-node profiler windows under the FOOWW baseline, HSA_ENABLE_SDMA=0 versus 1.

## Tree position

Original independent operator or diagnostic packup from the Muse experiment workspace.

## Propose reason

Use a measured control and candidate at the specified input and serving environment. The retained result addresses the scoped bottleneck.

## How to run

Use the recorded config and calibrated/kernel profiling Task to collect equivalent capture windows. Replay checks the source observations and file hashes; the original complete traces are referenced by digest.

Run `sh items/command` from this content directory to verify selected projection hashes and arithmetic on CPU.

## Result

Changing SDMA to 1 reduced mean sampled VERIFY from 66.4 to 48.3 ms. The source observes elimination of the slow mode in the captured comparison.

Correctness evidence: Actual bounded profiler captures from all ranks. P1b had 29 fast and 16 slow VERIFY steps at approximately 48.3/102.8 ms; P2b recorded 49/49 fast steps, zero slow.

[Measured rows](items/result/summary.json).

## Environment

[Source measurement environment](items/env/environment.md).

## Watch out

One trace per configuration, nearby but unequal live batch populations. This is measured runtime/profile behavior; the precise mechanism and whole-serving throughput are outside this evidence claim.

## Feed back

Reuse the measured operating conditions and recorded output checks when applying the method to another workload.

## Sources

[Source file hashes and selection](../SOURCE.json).
