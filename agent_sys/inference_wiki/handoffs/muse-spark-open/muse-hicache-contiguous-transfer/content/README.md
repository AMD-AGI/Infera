# Muse contiguous HiCache host/device transfers

## Purpose

MI355X one-GPU production HiCache transfer_hicache_all_layer_staged_lf_pf call, Muse contiguous page allocations.

## Tree position

Original independent operator or diagnostic packup from the Muse experiment workspace.

## Propose reason

Use a measured control and candidate at the specified input and serving environment. The retained result addresses the scoped bottleneck.

## How to run

Reproduce the production transfer entry with the provided overlay and same contiguous page placement; compare copied contents before timing.

Run `sh items/command` from this content directory to verify selected projection hashes and arithmetic on CPU.

## Result

16-layer pool contiguous backup changed from 810 to 14 copies, and 10.35→0.74 ms. The 46-layer pool measured 11.68→1.66 ms.

Correctness evidence: The source matched destination data for incumbent and grouped-copy path.

[Measured rows](items/result/summary.json).

## Environment

[Source measurement environment](items/env/environment.md).

## Watch out

Requires contiguous host allocation runs. Scoped data-transfer benchmark, not a serving throughput measurement.

## Feed back

Reuse the measured operating conditions and recorded output checks when applying the method to another workload.

## Sources

[Source file hashes and selection](../SOURCE.json).
