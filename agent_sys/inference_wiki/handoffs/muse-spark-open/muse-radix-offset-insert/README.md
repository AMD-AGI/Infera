# Muse host radix cache insert walk with key offsets

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `scope:aggregated` `layout:aggregated` `model:muse-spark-open` `moe:routed` `attention:swa` `attention:full` `engine:sglang` `hardware:mi355x` `evidence:historical` `goal:max-tput`

**Primary evidence** [Successful source projection](content/README.md)

**Producing task** [Related Wiki task](../../../tasks/kf_kernel_optimization/README.md).

## Purpose

Muse served Python UnifiedTreeCore, SGLang 1020; CPU host-side deep-conversation cache insert walk.

## Run and environment

[Recorded environment](content/items/env/environment.md).

## Results

At 474,480 prefix tokens and depth 199, insert time fell 18.08→2.32 ms; whole checkpoint 19.15→6.22 ms. Six selected positive turn measurements preserve scaling.

The source compared 1500 seeded operations per tested page-size config, with identical insert results, cache actions, canonical tree snapshots and allocator availability.

[Measured rows](content/items/result/summary.json).

## Reproduction

Use supplied overlay, ckpt_micro.py and equiv_test.py in serving image; run CPU lockstep equivalence before timings.

Run `sh content/items/command` to check saved evidence on CPU.

## Limitations

Page 1 and page 16 FULL+SWA scope. Bigram path is outside the exercised correctness scope. CPU-stage effects only.

## Evidence

- [Source hashes and publication selection](SOURCE.json)
- [Measured result](content/items/result/summary.json)
