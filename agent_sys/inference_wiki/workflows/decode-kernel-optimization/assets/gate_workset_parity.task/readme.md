# Recompute served versus in-process parity

The workset and profile inputs follow `operator_workset_extraction`, `kernel_profiling` and `decode_bench_tool_build`. Apply the native scoped parity gate to those inputs.

The program reads the three staged load, serving and workset records. It verifies candidate row and GEMM shape contracts, matches served windows to Tool 3 by ID and graph bucket, checks matched image, accounting and acceptance mode, and requires Tool 2 timing evidence. A usable pair has at least 90% family coverage, at most 5% total difference and at most 10% material-family and Tool 2 timing difference. Unmatched buckets require explicit gap reasons. A failed pair blocks the flow. A partial result scopes Forge to the tested buckets and original length caps. Archived parity supports performance screening.

The VERIFY range must fit the named bin, and its smallest and largest observed batches must both round up to the declared graph bucket. Unmeasured graph buckets require a gap explanation even when another bucket in the same bin passed.
