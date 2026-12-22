# Kimi-K3 scratch policy completed constrained load window

**Tags** `agent_sys_type:handoff` `attention:kda` `attention:mla` `bottleneck:runtime` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:aggregated` `main_propose:auxiliary` `method:runtime` `model:kimi-k3` `moe:routed` `scope:aggregated` `stage:all` `workload:agentic`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-experiment/README.md).

## Purpose

Kimi-K3 scratch policy completed constrained load window.

## Run and environment

Kimi-K3 SGLang on MI355X, TP8/DCP8 DSpark and HiCache constrained configuration C44. Scratch policy adjusted from inherited HSA_NO_SCRATCH_RECLAIM=1 to 0.

## Results

Inherited no-reclaim mode repeatedly crashed 3/3 at about 45–50 min. Setting HSA_NO_SCRATCH_RECLAIM=0 completed a clean 1800 s C44 diagnostic window with cache hit 0.95. The later r4 native output gate is documented separately. One clean run against three crashes is supporting evidence, not established stability.

[Structured evidence](content/items/result/summary.json).

## Reproduction

Record effective HSA scratch policy and device memory during the same constrained run. Compare the inherited no-reclaim flag with HSA_NO_SCRATCH_RECLAIM=0; verify no resource faults and completed window before considering any serving claim.

## Limitations

Single successful constrained run, not a repeated comparison; exact fault cause not fully isolated. The later r4 configuration (still HSA_NO_SCRATCH_RECLAIM=0) hung at C44 about 16 min into its window, with VRAM at 307.8–309.2 of 309.2 GB after creeping up from about 290 GB over about 1 h. No inferred throughput uplift or unrestricted long-window correctness.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/scratch-window-recovery.txt)
