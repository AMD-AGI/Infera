# Forge scoped decode kernels

Use the canonical Wiki Task `kf_kernel_optimization` for the bounded kernel campaign and its evidence contract.

Read the workset and parity receipt. Use the maintained Infera `agent-sys-kernel-forge` skill with the workset adapter on an assigned GPU. Record the Forge, engine, kernel library and hardware revisions, matched graph buckets, held-out cases and runtime budget. Rank targets by total step share and achievable headroom. Require exact dispatch dimensions in the cases. Keep unrelated hot collectives as separate optimization opportunities.

Start with the production incumbent. Time candidate and reference under the same sealed harness. Validate using held-out rows, inputs, tolerances and repeated measurements. After each round compare the engaged bundle in Tool 3. Aim for 2× per top operator. The C320 hand-off bars for live serving are at least 1.5× per selected operator in independent sealed remeasurement and at least 10% reduction in the full Tool 3 step for the bundle. Preserve any user exception with the evidence and exact candidate scope. A result below the threshold with no exception can be recorded as open and must not launch serving A/B.

Publish `AGENT_SYS_OUTPUT_KERNEL_CAMPAIGN_SUMMARY` with `items/text.json` fields `status`, `candidate_scope`, `candidates`, `independent_remeasure` and `inproc_ab`. Attach actual candidate source, rejected and fallback shapes, correctness and timing records. Carry the parity scope unexpanded.

Set `status` to `ready`, `open` or `rejected`. A ready record names the exact `candidate_scope` (bins → bucket lists, ISL and OSL caps), the selected `candidates` (operator IDs), and `independent_remeasure` (one record per selected operator, with operator, speedup, correctness_passed and evidence). Its `inproc_ab` contains control_ms, candidate_ms, correctness_passed and evidence. If the historical timing bars were relaxed explicitly, record `user_exception` with authorization reference and reason. The input gate before reintegration enforces these bounds.
