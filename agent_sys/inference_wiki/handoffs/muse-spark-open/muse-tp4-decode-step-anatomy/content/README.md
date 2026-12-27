# Muse TP4/EP4 C40 decode step diagnostic

## Purpose

Muse 1106 SGLang TP4/EP4 C40 VERIFY profiling, actual server batch 26 and prefill-inclusive capture; read wall-time split, device counters and collective microbench results.

## Tree position

Original independent operator or diagnostic packup from the Muse experiment workspace.

## Propose reason

Use a measured control and candidate at the specified input and serving environment. The retained result addresses the scoped bottleneck.

## How to run

Reproduce through the calibrated profiling and kernel profiling Tasks with the matching server shape and phase window. Replay checks source-selected artifacts on CPU.

Run `sh items/command` from this content directory to verify selected projection hashes and arithmetic on CPU.

## Result

VERIFY 42.62 ms, DRAFT 2.41 ms at observed bs26. The recorded per-kernel device breakdown and successful diagnostic rows are included.

Correctness evidence: The successful profiles recorded scoped timing, phase and shape evidence; no optimization verdict is asserted.

[Measured rows](items/result/summary.json).

## Environment

[Source measurement environment](items/env/environment.md).

## Watch out

Timing evidence is phase and shape bounded; the complete original trace is external.

## Feed back

Reuse the measured operating conditions and recorded output checks when applying the method to another workload.

## Sources

[Source file hashes and selection](../SOURCE.json).
