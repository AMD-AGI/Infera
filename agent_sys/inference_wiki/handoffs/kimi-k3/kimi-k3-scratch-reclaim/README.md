# Kimi-K3 scratch policy completed constrained load window

**Tags** `agent_sys_type:handoff` `attention:kda` `attention:mla` `bottleneck:runtime` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:aggregated` `main_propose:auxiliary` `method:runtime` `model:kimi-k3` `moe:routed` `scope:aggregated` `stage:all` `workload:agentic`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-experiment/README.md).

## Purpose

Kimi-K3 scratch policy completed constrained load window.

## Run and environment

Kimi-K3 SGLang on MI355X, TP8/DCP8 DSpark and HiCache constrained configuration C44. Scratch policy adjusted from inherited HSA_NO_SCRATCH_RECLAIM=1 to 0.

## Results

Inherited no-reclaim mode repeatedly crashed 3/3 at about45–50min. Setting HSA_NO_SCRATCH_RECLAIM=0 completed a clean1800s C44 diagnostic window with cache hit0.95. The later r4 native output gate is documented separately. The clean window is shorter than prior crash onset and cannot establish stabilization over that onset.

[Structured evidence](content/items/result/summary.json).

## Reproduction

Record effective HSA scratch policy and device memory during the same constrained run. Compare the inherited no-reclaim flag with HSA_NO_SCRATCH_RECLAIM=0; verify no resource faults and completed window before considering any serving claim.

## Limitations

Verified scoped stabilization observation, one successful constrained run; exact fault cause not fully isolated. Later allocator pressure caused a different hang. No inferred throughput uplift or unrestricted long-window correctness.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/scratch-window-recovery.txt)
