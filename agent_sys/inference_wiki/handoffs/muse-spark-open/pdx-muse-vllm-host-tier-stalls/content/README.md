# Muse exact host cache LRU index removes compaction cost

## Purpose

CPU host KV LRU policy for the vLLM Muse cache tier, original and exact-order replacement on source chunk streams.

## Tree position

Original independent operator or diagnostic packup from the Muse experiment workspace.

## Propose reason

Use a measured control and candidate at the specified input and serving environment. The retained result addresses the scoped bottleneck.

## How to run

Apply the source patch and run the included differential and stream tests against the recorded upstream implementation, supplying compatible vLLM cache classes.

Run `sh items/command` from this content directory to verify selected projection hashes and arithmetic on CPU.

## Result

2M/7000 CPU stream: 71.4→51.8 s total, complete_load max 2.010→0.003 s. 500k/2000 CPU stream: 10.6→7.8 s total. The served diagnostic observed a compaction mechanism on the scheduler thread.

Correctness evidence: Source random differential tests passed (400×4000 operations, then 100×2000 against upstream main); 500k stream had identical evictions, store outcomes and full state.

[Measured rows](items/result/summary.json).

## Environment

[Source measurement environment](items/env/environment.md).

## Watch out

CPU/stall target proven. Whole-serving throughput contribution requires a separately accepted full test.

## Feed back

Reuse the measured operating conditions and recorded output checks when applying the method to another workload.

## Sources

[Source file hashes and selection](../SOURCE.json).
