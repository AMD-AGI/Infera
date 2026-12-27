# Muse TP4 scratch allocation runtime stability fix

## Purpose

SGLang Muse TP4/EP4 1106, C40, same-node runtime scratch issue. Set HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0.

## Tree position

Original independent operator or diagnostic packup from the Muse experiment workspace.

## Propose reason

Use a measured control and candidate at the specified input and serving environment. The retained result addresses the scoped bottleneck.

## How to run

Take a matching server runtime config and apply the environment flag before starting workers. Check complete measurement windows and error logs on the affected device. Reproduce with the original deployment prerequisites.

Run `sh items/command` from this content directory to verify selected projection hashes and arithmetic on CPU.

## Result

The source records repeated scratch-allocation interruptions before the setting and a completed full window after it on the affected node. A second node completed the setting-enabled test.

Correctness evidence: Successful runtime window, 4,550 completed requests and 3,625 QPS samples, zero observed crash lines; TP1 VRAM stabilized at 185–199 MB free for more than one hour.

[Measured rows](items/result/summary.json).

## Environment

[Source measurement environment](items/env/environment.md).

## Watch out

Observed successful runtime recovery. One clean complete source observation on the affected node; exact scratch mechanism is not fully established. No serving throughput or output correctness claim follows from stability alone.

## Feed back

Reuse the measured operating conditions and recorded output checks when applying the method to another workload.

## Sources

[Source file hashes and selection](../SOURCE.json).
