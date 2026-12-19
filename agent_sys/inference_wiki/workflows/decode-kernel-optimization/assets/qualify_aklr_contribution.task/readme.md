# Qualify the AKLR contribution

Follow `kf_kernel_optimization` and `agentx_experiment_review` for scoped candidate and comparison evidence.

Read the kernel and reintegration outputs. Use the maintained Infera AKLR adapter and the current AKLR source, schemas and tested SGLang image. Map per-op worksets to native AKLR contract IDs and routes, with exact dimensions, baseline and version guards. Run native `aklr validate`, with at least one correct workload per kernel file at 1.05× over its AKLR baseline for the historical policy, plus audit checks. Confirm runtime engagement with `AKLR_TRACE`, including measured not-faster/numerics, unmatched workload and unsupported dispatch fallbacks. Match the candidate image and active code. Source PR merge and measured-registry publication are separate events.

Use same-node route off/on end-to-end evidence for the applicable route bar, preserving measured and unmeasured results per PR. Prepare one contribution record per operator and link opened upstream PRs when available. Keep the full candidate decision, rollback and source boundaries in the final record. An open or rejected reintegration outcome cannot be reported as production-qualified.

Publish `AGENT_SYS_OUTPUT_AKLR_PR_RECORD` with `items/text.json` fields `status`, `contributions`, `route_evidence`, `unresolved` and `source`. Attach test results and upstream references for opened proposals.
