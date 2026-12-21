# Capture calibrated served decode windows

Read the baseline and load-shape handoffs. Use the wiki `tasks/calibprof_server_profile` task and its live profiling kit. Install and check the pinned Jiejing hook before worker start. Use the selected node's timing baseline, separate each profiler arm and trigger after the requested D bin stabilizes. Check every physical D worker and at least 20 VERIFY iterations per rank, graph replay, capture bounds, attribution, symbol resolution and trace digests using the specialist task's validator. Select separate windows when one bucket cannot establish another. List unobserved bins explicitly.

Reconcile phase-specific family and per-kernel totals. Derive ranking on VERIFY plus DRAFT and keep VERIFY-only shares labeled separately. Export logged or instrumented served GEMM shapes along with the loader configuration. GPU replay timing and actual input-dimension evidence can come from separate instrumentation arms. Keep source, graph and dispatch coordinates sufficient for the in-process comparison.

Publish `AGENT_SYS_OUTPUT_SERVED_PROFILE_SUMMARY` with `items/text.json` fields `measurements` and `gemm_shapes` (NxK to observed M values). Every `measurements` entry supplies `id`, `bin`, `bucket`, `verify_bs`, `capture` set to `calibrated-live`, `image_digest`, `phase_basis`, `acceptance_mode`, `context_basis`, `source`, `family_ms` and `kernel_ms`. Attach the specialist validator result and measurement provenance.

For each measurement ID, retain the matching native calibrated-profiler artifact in `items/captures/<id>/` with its own `items/kit` and `items/result` (including `calib_families.md`). Export actual observed GEMM dimensions as `items/result/gemm_shape_observations.csv` with columns n,k,m. The validator runs the specialist check on each window and recomputes the combined VERIFY and DRAFT family timing and shape sets.

Derive `verify_bs` as `[min, max]` of the VERIFY event `bs` values across all
worker sidecars in `items/result/steps/` of that capture. Check each worker
against `table.json`. Use a window inside a single named running bin. Set
`bucket` to the smallest captured graph size at least as large as the
observed maximum over ranks. For each of VERIFY and DRAFT, the attributed
family sum must be within 2% of the rank mean of `kernel_ms_per_step`.
Record the image digest and acceptance mode from the resolved launch,
and keep independent provenance for the GEMM observations.
