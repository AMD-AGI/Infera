# AgentX handoff contract

One atomic handoff answers one optimization question or gives an overview linking to atomic children. Start from the existing reproducible handoff layout. Keep values, case-specific reasoning, environment and commands in artifacts. Put transferable procedures in method references and register examples in the [knowledge map](knowledge-map.md).

| Component | Contract |
|---|---|
| README | Purpose, Tree position, Propose reason, How to run, Result, Environment, Watch out, Feed back and Sources |
| Propose reason | Observed symptom, hypothesis and alternative, control, and evidence that would distinguish them |
| Feed back | Outcome, evidence limits, what can transfer, next discriminator and which branch this result changed |
| `items/result/summary.json` | Existing node/status/transferability/headline context plus machine-readable run values, controls, comparison classes and source locators and UTC evidence dates |
| `items/env/` | Recorded layout, GPU count, engine and artifact identities, trace/protocol and acceptance. Use role aliases for nodes |
| `items/command` | Executable and shell-parseable. State whether it replays saved evidence, drives hardware, or requires an external pinned kit |
| Further items | Small auditable evidence/patches. Reference large artifacts by source, identity and digest. Include no credential values |

Use task `agentx_experiment_review` to produce the checked version-1 `agentx_experiment_evidence` kind. Its two validators require the standard content layout, then evaluate the JSON Schema, source/run links, matched context and recomputed percentages. The native content gate checks the README headings. The evidence validator requires the standalone command, verifier and schema to match the task's trusted copies or a released version listed by SHA-256 in `replay_versions.json`, so a compatible update to the verifier does not force existing handoffs to be re-sealed. Append the previous hashes there before changing a trusted copy. The verifier audits historical evidence without re-running the original GPU workload. It cannot infer the truth of a transcribed source, so verify against the cited artifact and retain the evidence boundary.

## Layout tags

- `layout:aggregated` for one engine instance sharing accelerators between prefill and decode, also called `mix` or `aggregated`. Legacy `layout:colocated` is used as an alias for that meaning in older records.
- `layout:pd-disaggregated` for separate prefill and decode legs. Use `placement:same-node` or `placement:cross-node` when relevant; same-node placement can still be PD.
- `layout:mixed` for a comparison spanning layouts and `layout:layout-independent` for a procedural record that has no measured topology. Keep model/engine/GPU/architecture search tags separate.

Use `matched` for same-node, same-regime, fixed-concurrency arms with the specified lever isolated. Record a short, different-device-set, contaminated or otherwise incomplete comparison as `directional`. Use `operating-point` for a bracket or published frontier and `historical` across regimes. Record patch-level equivalence separately from model-level quality. Legacy handoffs retain their original kinds and compatible fields.

Use stable node IDs as edges with a short relation such as `depends-on`, `enables`, `feeds`, `related` or `analogue-of`. Keep enough context to distinguish re-opening a previously rejected lever from repeating the same test.
