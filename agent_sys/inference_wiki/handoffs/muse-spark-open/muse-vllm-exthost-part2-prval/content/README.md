# Muse vLLM skip unused all-SWA chunked-context metadata

## Purpose

vLLM ROCm nightly 0.34.0rc1.dev1163+geff4de9be, MI355X, C58, official 3600 s; two concurrent servers sharing 512 GiB each; isolated all-SWA builder metadata skip on the existing host-tier preview base.

## Tree position

Original independent operator or diagnostic packup from the Muse experiment workspace.

## Propose reason

Use a measured control and candidate at the specified input and serving environment. The retained result addresses the scoped bottleneck.

## How to run

Apply the exact source patch for the target attention builder. Reproduce using the included pair configs and original session script on a compatible allocation, with the same host-tier budget.

Run `sh items/command` from this content directory to verify selected projection hashes and arithmetic on CPU.

## Result

Half-swapped pairs: 26,019.7→26,911.9 (+3.43%) and 26,372.2→27,704.7 (+5.05%) tok/s/GPU, mean +4.25% (27,308.3 vs 26,195.95).

Correctness evidence: Corrected test commit 2b8492d: full attention tests 129 passed, new targeted tests 4 passed. Source checks assert the zero-chunk behavior for all-SWA groups and the existing computation for full or mixed groups. All four A/B runs passed benchmark validation.

[Measured rows](items/result/summary.json).

## Environment

[Source measurement environment](items/env/environment.md).

## Watch out

Source has two official pairs only; raw host-site result files were referenced externally by the original log. Reproduce at the documented budget before transferring to another serving layout.

## Feed back

Reuse the measured operating conditions and recorded output checks when applying the method to another workload.

## Sources

[Source file hashes and selection](../SOURCE.json).
