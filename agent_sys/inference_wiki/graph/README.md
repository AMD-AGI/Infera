# Inference Wiki decision graph

The shared Graph models the relationships between reusable diagnostic and
executable Tasks. An authoritative relationship binds one solution to one
performance-limiting cause. Diagnostic methods supply the observations and
discriminators needed to assess that cause. Individual Handoffs and scoped
experience ratings supply the evidence for selecting a candidate.

See the [design principles](../DESIGN.md) and [maintenance protocol](../MAINTENANCE.md)
for the contribution contract and rating rubric.

## Use the graph during optimization

Use the [serving optimization Workflow](../workflows/serving-optimization/README.md)
to establish the objective, workload, baseline and resource budget. After
a measured run, identify observed signals and choose relevant diagnostic
Tasks. Read their measurement contracts, examples and output limitations.
A diagnosis can produce multiple candidate causes. One cause can have
multiple solutions. Assess applicability from the actual measurements,
consult the matching relationships, and choose the next experiments.
Recollect observations when the binding stage changes.

From the Infera checkout:

```sh
route=agent_sys/inference_wiki/utils/route.py
python3 agent_sys/inference_wiki/utils/find.py agent_sys_type:task role:diagnostic
python3 "$route" diagnostics --tag stage:d
python3 "$route" causes --tag model:glm-5-2
python3 "$route" candidates --cause "$CAUSE_ID" --tag stage:d
python3 "$route" show "$RELATIONSHIP_ID"
```

The same lookup works across model families and serving layouts. Multiple
`--cause` options include several candidate causes. Repeated `--tag`
options require all the specified applicability tags. Use `--query` to
inspect the recorded mechanism, action, signs or evidence text and
`--diagnostic` to find relationships supported by a particular Task.
Add `--json` to inspect complete authored records or reverse lookups.
The lookup returns matching candidates in stable ID order. Experience
scores and measured controls remain visible for the Agent's own decision.

Resolve any referenced Task or Handoff using its stable ID:

```sh
python3 "$route" task queue-residence
python3 "$route" handoff dcp-pack-fix
python3 "$route" candidates --tag model:muse-spark-open
python3 "$route" candidates --tag model:deepseek-v4-1-flash
```

The Handoff contains the primary observation and any reproduction
material for an admitted execution. Keep the source context, including
simulated acceptance, external measurements, operating-point changes and
uncertainty. Use stage-specific checks in the [diagnostic Task contract](../tasks/diagnostic-observations.md)
to collect evidence for a new cause hypothesis.

## Authoritative records and generated views

| Location | Purpose |
| --- | --- |
| [route.schema.json](route.schema.json) | Versioned contract for one solution, one target cause, diagnostics, evidence and independent experience records. |
| [routes/](routes/) | Authored relationships with their stable IDs. Use these files to extend solution-owned knowledge. |
| [index.json](index.json) | Generated reverse lookup by cause, diagnostic Task, executable Task, Handoff and tags. |
| [source-coverage/](source-coverage/) | Auditable accounting of reviewed source material, including observations and duplicates. |
| [coverage.md](coverage.md) | Review counts and source dispositions for the current revision. |

The [Handoff collection](../handoffs/README.md) preserves evidence and
practical outputs. The [Task collection](../tasks/README.md) specifies how
to execute work, including shared diagnostic methods. Graph relationships
record the candidate action, its cause, supporting signs, diagnostic tasks,
verification and pitfalls. Different model-specific results use the same
relationship contract and preserve their own context.

The experience-data protocol defines integer ratings from -3 to 3.
The public Graph admits only experimentally demonstrated,
correctness-qualified effective solutions and their positive experiences.
Each relationship requires at least one qualifying positive experience.
Keep complete untested, neutral, ineffective, adverse, and invalid
optimization records in the original source collection. Retain concise
applicability and pitfall explanations in admitted relationships. See the
[public release eligibility rules](../MAINTENANCE.md#public-release-eligibility).

## Contribute and validate

Add or extend a relationship according to the maintenance protocol,
reusing existing Tasks and causes where applicable. Record new evidence as
a separate experience. Give new relationships stable semantic IDs, and
retain the source locator for every claim. Regenerate the index and validate
the complete graph and Wiki:

```sh
python3 agent_sys/inference_wiki/utils/route.py build-index
python3 agent_sys/inference_wiki/utils/route.py check
python3 agent_sys/inference_wiki/utils/check_wiki.py
```

These commands verify structure, canonical references, source dispositions
and the generated reverse view. Semantic review compares the relationship
and each experience to the underlying evidence.
