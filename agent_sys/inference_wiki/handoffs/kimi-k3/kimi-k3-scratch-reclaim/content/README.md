# Kimi-K3 scratch policy completed constrained load window

Recorded historical evidence; no additional experiments were run during publication.

## Result

Inherited no-reclaim mode repeatedly crashed 3/3 at about45–50min. Setting HSA_NO_SCRATCH_RECLAIM=0 completed a clean1800s C44 diagnostic window with cache hit0.95. The later r4 native output gate is documented separately.

[Structured result](items/result/summary.json)

## Environment

Kimi-K3 SGLang on MI355X, TP8/DCP8 DSpark and HiCache constrained configuration C44. Scratch policy adjusted from inherited HSA_NO_SCRATCH_RECLAIM=1 to 0.

## Reproduce

Record effective HSA scratch policy and device memory during the same constrained run. Compare the inherited no-reclaim flag with HSA_NO_SCRATCH_RECLAIM=0; verify no resource faults and completed window before considering any serving claim.

## Limitations

Verified scoped stabilization observation, one successful constrained run; exact fault cause not fully isolated. Later allocator pressure caused a different hang. No inferred throughput uplift or unrestricted long-window correctness.

## Evidence

- [scratch-window-recovery.txt](items/result/source/scratch-window-recovery.txt)

[Source manifest](../SOURCE.json)
