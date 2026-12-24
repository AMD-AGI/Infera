# Qualify the AKLR contribution

Follow `kf_kernel_optimization` and `agentx_experiment_review` for scoped candidate and comparison evidence.

Read the kernel and reintegration outputs. Use the maintained Infera AKLR adapter and the current AKLR source, schemas and tested SGLang image. Map per-op worksets to native AKLR contract IDs and routes, with exact dimensions, baseline and version guards. Run native `aklr validate`, with at least one correct workload per kernel file at 1.05× over its AKLR baseline for the historical policy, plus audit checks. Confirm runtime engagement with `AKLR_TRACE`, including measured not-faster/numerics, unmatched workload and unsupported dispatch fallbacks. Match the candidate image and active code. Source PR merge and measured-registry publication are separate events.

Use same-node route off/on end-to-end evidence for the applicable route bar, preserving measured and unmeasured results per PR. Prepare one contribution record per operator and link opened upstream PRs when available. Keep the full candidate decision, rollback and source boundaries in the final record. An open or rejected reintegration outcome cannot be reported as production-qualified.

Publish `AGENT_SYS_OUTPUT_AKLR_PR_RECORD` with `items/text.json` fields `status`, `contributions`, `route_evidence`, `unresolved` and `source`. Attach test results and upstream references for opened proposals.

Attach `items/result/summary.json` and the measured `speedup_table.csv` from the AKLR harness. Keep `contributions` equal to source `prs`, `route_evidence` as a map keyed by PR number to its `e2e_bar` and `status` equal to the source status. For a new or expanded route, require at least 2% same-node off/on gain under the historical AKLR policy. Retain exact kernel correctness and actual serving qualification separately; a production-qualified record includes `serving_correctness` in the source summary with `independent_reference_passed: true`, `acceptance_mode: native`, and an evidence reference on the exact integrated build. Use open status when a required route or final serving gate is unresolved.

For an open contribution, list outstanding qualification issues in `unresolved`. A production-qualified result requires an empty list, every kernel bar met and every applicable route bar met. If a route bar is not required, record `e2e_bar.required: false` and a reason explaining applicability.

Export one row per measured schema from `aklr validate` in
`items/result/speedup_table.csv`. Required columns are
`pr,op,schema,workloads,measured,min,max,n_ge_1p05`. Record integer counts
and the measured speedup bounds. With no measurements, leave the bounds
blank and omit both summary bounds. Each PR needs a unique positive number,
state, head and both bar decisions. Include `merged_at` for merged PRs.

For production qualification, copy the upstream `kernel_reintegration_result`
files `items/text.json`, `items/result/summary.json` and `items/result/e2e_ab.csv`
under `items/result/reintegration/`, preserving those relative paths. Copy
its `candidate_scope` into the AKLR summary. The gate replays the attached
serving check and requires a kept verdict with matching scope. Verify the
snapshot against the run store before release. Independently qualify
`serving_correctness` on the actual AKLR integration. Use `open` for a
contribution with no qualified reintegration.
