# Inference Wiki decision graph

The shared Graph models the relationships between reusable diagnostic and
executable Tasks. An authoritative relationship binds one solution to one
performance-limiting cause. Diagnostic methods supply the observations and
discriminators needed to assess that cause. Individual Handoffs and scoped
experience ratings supply the evidence for selecting a candidate.

Begin with the [Wiki README](../README.md) for entry points. The
[design principles](../DESIGN.md) define the relationship and rating
contract, and the [maintenance guide](../MAINTENANCE.md) describes its
contribution process.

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
python3 "$route" candidates --cause decode-moe-collective-traffic --tag stage:d
python3 "$route" show moe-custom-allgather-reduce-scatter
```

The example selects the decode MoE collective-traffic cause and currently
returns three candidate solution relationships. Inspect their conditions,
verification steps, pitfalls and individual experiences before choosing one
or more experiments. The same lookup works across other causes, model
families and serving layouts.

Repeated `--cause` options include any of the specified cause IDs. Repeated
`--tag` options require all the specified tags stored on the relationship.
Use `--query` for a case-insensitive search of the relationship text,
`--diagnostic` to select relationships referencing a diagnostic Task, and
`--handoff` to select relationships supported by a Handoff. Add `--json`
to `candidates` or `show` for complete authored records, or to `causes` or
`diagnostics` for grouped results. The lookup returns matching candidates
in stable ID order. Experience scores, measured controls and applicability
remain visible for the Agent's own decision. The general `find.py` tool
also exposes generated `kind:route` and `cause:<id>` tags for search.

Resolve any referenced Task or Handoff using its stable ID:

```sh
python3 "$route" task queue-residence
python3 "$route" handoff dcp-pack-fix
python3 "$route" candidates --handoff dcp-pack-fix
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
| [route.schema.json](route.schema.json) | Versioned structural contract for one solution, one target cause, diagnostics, evidence and individual experience records. |
| [routes/](routes/) | Authoritative solution-owned relationships, one JSON file per stable relationship ID. |
| [index.json](index.json) | Generated path lookup `routes` and reverse lookups `by_cause`, `by_diagnostic_task`, `by_solution_task`, `by_handoff` and `by_tag`. |
| [source-coverage/](source-coverage/) | Authored source-disposition ledgers for retained evidence and supporting observations, with links to corresponding relationships. |
| [coverage.md](coverage.md) | Generated counts of canonical entries, relationships, distinct causes, individual experiences, model contexts and retained source dispositions. |
| [Handoff index](../handoffs/INDEX.md) | Generated list of canonical Handoffs by model context. |

The [Handoff collection](../handoffs/README.md) preserves evidence and
practical outputs. The [Task collection](../tasks/README.md) specifies how
to execute work, including shared diagnostic methods. Graph relationships
record the candidate action, its cause, supporting signs, diagnostic tasks,
verification and pitfalls. Different model-specific results use the same
relationship contract and preserve their own context.

Relationships addressing the same cause share a stable `cause.id` and
`cause.title`. Their diagnostic observations and context-specific evidence
remain in the individual relationship records. Use semantic IDs in links
and lookup commands. The C and R labels in the temporary review diagrams
refer to positions in a particular rendering.

The shared structural schema accommodates integer experience scores from
-3 to 3 for private review records. Its structural contract allows an
empty experiences array when a relationship carries the
`unverified_by_experiment` tag. The public release validator in `utils/route_records.py` additionally
requires a nonempty experiences array, restricts each score to +1 through
+3, excludes `unverified_by_experiment` from relationship and experience
tags, and checks canonical references. Semantic review must establish
that each published experience is an experimentally demonstrated,
correctness-qualified effective result. Keep complete untested, neutral,
ineffective, adverse and invalid optimization records in the original source
collection. Retain concise applicability and pitfall explanations in admitted
relationships. See the [public release eligibility rules](../MAINTENANCE.md#public-release-eligibility)
and the temporary [release exclusion table](../review/excluded-optimizations.zh-CN.md).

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

`build-index` regenerates `graph/index.json`, `graph/coverage.md` and
`handoffs/INDEX.md`. The checks verify the schema, public-admission fields,
canonical references, retained source dispositions and generated views.
Semantic review compares each relationship and experience to the underlying
experimental evidence under the public release eligibility rules.
