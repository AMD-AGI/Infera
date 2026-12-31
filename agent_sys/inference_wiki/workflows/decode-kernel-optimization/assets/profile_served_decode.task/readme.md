# Capture calibrated served decode windows

Read the baseline and load-shape handoffs. Use the wiki `tasks/calibprof_server_profile` task and its live profiling kit. Install and check the pinned calibrated profiler hook before worker start. Use the selected node's timing baseline, separate each profiler arm and trigger after the requested D bin stabilizes. Check every physical D worker and at least 20 VERIFY iterations per rank, graph replay, capture bounds, attribution, symbol resolution and trace digests using the specialist task's validator. Select separate windows when one bucket cannot establish another. List unobserved bins explicitly.

Reconcile phase-specific family and per-kernel totals. Derive ranking on VERIFY plus DRAFT and keep VERIFY-only shares labeled separately. Export logged or instrumented served GEMM shapes along with the loader configuration. GPU replay timing and actual input-dimension evidence can come from separate instrumentation arms. Keep source, graph and dispatch coordinates sufficient for the in-process comparison.

Publish `AGENT_SYS_OUTPUT_SERVED_PROFILE_SUMMARY` with `items/text.json` fields `measurements` and `gemm_shapes` (NxK to observed M values). Every `measurements` entry supplies `id`, `bin`, `bucket`, `verify_bs`, `capture` set to `calibrated-live`, `image_digest`, `phase_basis`, `acceptance_mode`, `context_basis`, `source`, `family_ms` and `kernel_ms`. Attach the specialist validator result and measurement provenance.

For each measurement ID, retain the matching native calibrated-profiler artifact in `items/captures/<id>/` with its own `items/kit` and `items/result` (including `calib_families.md`). Write `calib_families.md` from the capture's `table.json` with `items/kit/family_remap/calib_families_regen.py` of the `calibprof_server_profile` C320 example; the validator rebuilds each phase's family split from the kernel rows with the same family rules. Export actual observed GEMM dimensions as `items/result/gemm_shape_observations.csv` with columns n,k,m. The validator runs the specialist check on each window and recomputes the combined VERIFY and DRAFT family timing and shape sets.

Derive `verify_bs` as `[min, max]` of the VERIFY event `bs` values across all
worker sidecars in `items/result/steps/` of that capture. Check each worker
against `table.json`. Use a window inside a single named running bin
whose every VERIFY `bs` rounds up to one captured graph size, and set
`bucket` to that size. SGLang pads each step per rank or to the largest
batch over attention-DP ranks. The record does not show which, so parity
requires both ends of `verify_bs` to pad to `bucket`. This rule can refuse
a genuine window: when SGLang pads to the largest batch over ranks, a step on
which one rank dips to or below the next-smaller graph size still runs
`bucket`. On a "VERIFY range spans several graph buckets" refusal, judge it
from the per-rank step sidecars. If every step's largest batch over ranks pads
to `bucket`, the refusal is false; choose a window whose every rank stays in
`bucket`, or record that judgment and its evidence with the result. Otherwise
the window really mixes graph sizes; choose another window. For each of VERIFY
and DRAFT, the attributed family sum must be within 2% of the rank mean
of `kernel_ms_per_step`.
Record the image digest and acceptance mode from the resolved launch,
and keep independent provenance for the GEMM observations.
