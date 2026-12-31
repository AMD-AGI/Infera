# Review one AgentX experiment series

Turn an evidence bundle for one optimization question into one reviewable and reproducible evidence handoff. The input is an existing experiment or packup. Review is read-only and uses CPU-side analysis. The output records the decision and lets the next agent recompute the reported comparisons.

## Inputs

- Read `$EVIDENCE_DIR` using the requester-supplied brief in `$EXPERIMENT_QUESTION`. Start with the original intent, the run manifests and the machine-readable results. Use notes and working-process logs to recover decisions and qualifying failures.
- Retrieve matching knowledge by mechanism, deployment layout, engine and benchmark, using the Wiki model casebooks (`agent_sys/inference_wiki/handoffs/by-model/README.md`) and the Find candidate solutions section of the Wiki README (`agent_sys/inference_wiki/README.md`) in the source checkout. Read a relevant handoff's contract and Watch out before using its number.
- Record missing data as an evidence limitation. Keep actual effective configuration distinct from launch intent, and retain the exact pinned engine/checkpoint and GPU count that the evidence supports.

## Steps

1. State the observed symptom, the competing explanations, and the control that could tell them apart in `## Propose reason`. If a series changed its baseline, preserve both regimes.
2. Select the smallest practical set of source-backed rows. Retain controls, failed hypotheses and any follow-up that changed the decision. Record the source path, locator, and SHA-256 of the source file. Keep aliases for node equivalence. A run showing both directions of a change or a diagnostic uses a separate comparison with its own notes.
3. Use `matched` for same-node, same-regime, fixed-concurrency comparisons with one causal variable. Use `directional` for a short or confounded comparison, `operating-point` for a separately controlled change in concurrency, and `historical` for a cross-regime reference. Preserve simulation, approximation and quality-gate scope.
   Check first-round and preemption/warmup status, same-node A/A repeat spread,
   and A/B/A control order. The comparison replay
   `agent_sys/inference_wiki/utils/compare_measurements.py` in the source
   checkout can supply supplemental drift/bracket observations from the
   original scores. Retain score-window and token-accounting differences as
   explicit limits.
4. Write `## Feed back` with the measured disposition, confidence, where the lever transfers, the next discriminator, and which other lines it enables or retires. Put examples and benchmark numbers in the artifact.
5. Create the output at `$AGENT_SYS_OUTPUT_AGENTX_EXPERIMENT_EVIDENCE`. Follow the existing reproducible handoff layout. The README has Purpose, Tree position, Propose reason, How to run, Result, Environment, Watch out, Feed back, and Sources. Save `items/result/summary.json` with UTC evidence dates using the validator's schema and `items/env/environment.md` using recorded provenance. Copy the executable `replay_command.sh` from the validator directory to `items/command`. Record a scoped hardware procedure where the original kit supports it. Use names or aliases for dependencies, with secret values removed.
6. Recompute every comparison as `100 * (mean(candidate) / mean(control) - 1)`. Copy the evidence checker and schema from `assets/check_agentx_evidence_contract.validator/` under `items/code/` for portable replay. The output validator checks that the standalone replay kit matches these trusted files or a released version listed in `replay_versions.json`, then verifies structure, run-to-source linkage, matched-arm constraints and arithmetic. It cannot prove that a historical transcription or a hypothesis is true, so re-read the source and state its boundary.

## Done when

The cited inputs resolve in the supplied evidence, readers can rerun the arithmetic, the comparison classification matches the controls, and the feedback says what changed. A neutral or rejected outcome with enough evidence is a valid result.
