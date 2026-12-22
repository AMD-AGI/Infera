# Validate profile evidence

Run the calibrated profiler checker for each capture. Compare VERIFY
batch ranges with per-worker events and the rank table. Rebuild each
phase's family split from the table's kernel rows with the reference
family rules and require `calib_families.md` to match at its 3-decimal
rounding. Each phase's family total must match its measured rank mean
within 2%. Recompute the combined family timings and compare GEMM shapes
with the supplied observation CSV. The parity program resolves the bin and
graph bucket against the load grid.

Adapted from Infera Knowledge PR #22 at revision
`3a34d35b9e25c3e924d498ea5180d4f61a4cc046`. Verify the origin of the
attached measurements independently.
