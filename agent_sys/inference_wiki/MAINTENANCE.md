# Maintain and contribute to the Inference Wiki

Start from the [Wiki README](README.md) for user workflows and lookup
commands. The [design principles](DESIGN.md) define the architecture and
knowledge contracts. This guide defines the complete process for reviewing
source material, authoring or extending entries, validating relationships
and publishing an increment.

Maintain a rigorous, extensible structure with flexible use by agents.
Preserve stable identities, the actual source context and the evidence that
supports each admitted claim.

## Public release eligibility

Review the full source evidence before assigning a public disposition.
Admit an optimization only when an executed experiment demonstrates an
effective improvement in its stated target and satisfies the applicable
correctness and quality requirements. Check the actual comparator,
measurement scope, active configuration, repeat coverage and uncertainty.

An exact operator improvement is qualified at the operator boundary. A
serving claim requires qualifying serving evidence. An intervention with
a validated capacity, component latency, stability or correctness benefit
can qualify for that target. Review the measured component and the binding
stage independently of the whole-serving score. A neutral serving score
can accompany a useful component or capacity improvement at a different
bottleneck. Admit the demonstrated effect at its verified scope, preserve
the actual serving result as context, and retain the conditions for its use.
A simulated-acceptance result retains its actual acceptance contract and
applicable independent correctness evidence. Record known measurement
limitations shared by the baseline and candidate, and admit the comparison
only within its original qualified scope.

An experimentally demonstrated effective result can remain useful when its
original deployment record or complete Handoff is unavailable. Qualify the
surviving measured evidence, comparator, context and applicable correctness
before admission. Tag that individual experience `evidence:handoff-missing`,
add the same tag to its relationship, and record the original run identity,
source, missing artifacts and search in
[the recovery inventory](graph/missing-handoffs.json). Recover the original
material when it becomes available, link the validated Handoff, and update
both the tags and inventory. Every public experience requires either its
direct Handoff reference or a matching entry in this inventory. If the
cited source record declares a Handoff, link it; keep the inventory entry
only when that Handoff lacks the rated comparison, and name it with the
reason in the entry's `declared_handoff`.
`unverified_by_experiment` identifies the
separate case of an idea lacking experimental verification, which remains
in the private review collection.

Keep proven diagnostic, profiling, tool, reporting and auxiliary executions
that demonstrate their intended output. Preserve controls needed for an
admitted comparison. When reviewing bundled experiments, select the
successful arms and necessary controls, record transformations and source
digests, and preserve the complete original packup in its source location.

Withhold ineffective, adverse, invalid, neutral, unverified or inconclusive
optimization actions, their standalone Handoffs, nonpositive ratings and
full experimental artifacts from the public Wiki. Existing effective actions
can retain concise applicability limits and pitfall explanations. Keep the
complete evidence privately for future reconsideration. Record excluded
directions and experiments by identifier, subject and reason in the
temporary PR exclusion table under `review/`. A contribution from an
authorized original experiment workspace follows the same release
eligibility contract as a Knowledge repository contribution.

## 1. Review the source increment

Start from the latest [adoption ledger](versions.json) entry and its
complete list of currently adopted Infera Knowledge PRs. Apply the
[incremental source review procedure](workflows/reference/reviewed-evidence.md#find-new-source-material).

1. Record the UTC source review cutoff and source references. Compare the
   last Git revision date of each source file with the previous cutoff.
   Include changes on main and in previously adopted PRs.
2. Examine PRs absent from the adopted list, including open proposals.
   Review their available material even when their file dates precede the
   cutoff. A PR number records adoption of selected knowledge independently
   of its merge state.
3. Revisit previously held or partially adopted material when new
   qualifying evidence becomes available. Keep the source identity and
   disposition reasons available for subsequent review.
   For source rows classified as confirmed, supported, partial or
   confirmed with no overall gain, check the individual measured scopes,
   successful diagnostic operations and applicable correctness evidence.
   Identify the corresponding existing solution or establish the new
   cause/solution binding for each qualifying action. Record explicit
   source-specific reasons for excluded scopes and canonical references
   for duplicated evidence. A missing original Handoff follows the
   recovery protocol above.
4. Inventory the changed source records and their stable identities,
   evidence coverage, validation and publication boundaries. For authorized
   original experiment packups, compare original run identities and source
   file digests against the already published evidence. For the original
   experiment records pinned in the adoption ledger, review the commits after
   each pinned revision, including corrections to files the ledgers cite.
5. Decide which records extend a canonical entry, justify a new entry, or
   require exclusion or unresolved review. Record their dispositions.
   Update the adoption ledger after completing and validating the source
   review as described in section 8.

## 2. Organize the contribution

Use one canonical entry for each independent unit of knowledge and reuse
its stable ID in references. Match the relevant entry template.

| Knowledge type | Canonical location | Authoring contract |
| --- | --- | --- |
| Handoff or Example | `handoffs/<model>/<id>/README.md` | One completed execution or a source bundle with its admitted arms, required controls, actual output, reproduction and limitations. |
| Task or Tool | `tasks/<id>/README.md` | One repeatable operation, with prerequisites, steps, validation, similar and related Tasks, and eligible example references. Native packages include `main.yaml.in`. |
| Workflow or methodology | `workflows/<id>/README.md` | A Task composed of reusable operations, their execution relationships, decision logic and evidence. Native Workflows include `main.yaml.in` and `task-links.json`. |
| Graph relationship | `graph/routes/<id>.json` | One cause and solution binding with diagnostic Task references, action parameters, context, verification, source evidence and individual experience ratings. |
| Requirements and prompts | `prompts/` | Concise standing instructions, mission template and system-prompt guidance. |
| Unclassified | `unclassified/` | Temporary classification review queue. Resolve the type and release eligibility before publishing knowledge. |

Copy the applicable [Handoff](templates/handoff.md), [Task](templates/task.md)
or [Workflow](templates/workflow.md) template. Keep its level-two headings
in order, use level-three headings for detail and leave unknown sections
empty. The canonical page links the primary evidence or native assets.
Preserve attribution and label publication transformations to imported
source files. Other entries reuse the canonical page by link.

Model Handoffs use the directory corresponding to their recorded model.
Use `multi-model` when several model tags genuinely apply.
Replace the template's scope, goal and example model with the actual values.
Use `kind:task` for a native Task with `main.yaml.in` and `kind:tool` for a procedural Tool without it.
Attach the applicable model tags. Keep the Handoff's known producing Task
reference, or describe the original informal operation when a formal Task
does not yet exist.

## 3. Preserve the executed evidence

A Handoff is the product of a particular execution of a task. Preserve the
admitted execution's inputs, configurations, interventions, commands,
environment, actual outputs, validations and observed results. A public
optimization Handoff retains qualifying successful arms and their
required controls. A diagnostic or auxiliary Handoff records the
execution and output contract of its verified procedure.

Create one Handoff for each independently documented execution. An
original packup containing several experiments may remain one Handoff.
Distinguish its retained experiments and their individual evidence.
Split a source bundle only when complete independent records and their
attribution are available.

Keep imported evidence projections under the Handoff's `content/items/`
directory. The repository's archive exclusions preserve the reviewed
bytes and patch context in that directory. Use the Handoff's `SOURCE.json`
to record original and published checksums, and reference the assets from
the canonical Handoff page.

When another Handoff already publishes the same bytes, link that copy
instead of publishing the file again. Keep this Handoff's `SOURCE.json`
row as a provenance row: its `source_*` fields and a `projection` that
names the publishing Handoff and file, without `public_path` or
`public_sha256`. The publishing Handoff's row carries the canonical
checksum, and its alias table explains the file's path aliases.

Keep each new file within the repository size limit. For a large gzip
stream, record its `logical_path`, the ordered `gzip_parts` list and the
complete `uncompressed_sha256` in one source row. Give each physical
member its own `public_path` and `public_sha256` in `published_files`.
Use names such as `trace.part001-of-003.gz` for `trace.gz`. Concatenate
members in order and verify the decompressed bytes against the reviewed
projection. A single gzip file may also pin its uncompressed digest.

In an analysis Handoff, preserve the observations, intermediate artifacts
and outcome of that particular operation. Place reusable decisions about
causes and optimization actions in the Graph or Workflow. The Handoff
demonstrates execution and its output standard.

The Wiki uses the [Apache License 2.0](LICENSE). Preserve applicable
upstream license terms, copyright notices and attribution for retained
material, and include required license and NOTICE files.

Review publication eligibility, licenses, third-party material, private
paths, host details and credentials. Scan the complete public projection,
including scripts, launch configs, logs, file names and symlink targets.
Use portable mount destinations, explicit artifact and service variables,
and non-identifying host aliases. Represent credentials by variable names
or redacted placeholders. Preserve public attribution, actual technical
identifiers needed for replay, and repository-relative source locators and
source checksums; record each projection transformation and recompute the
published file checksums. A canonical Handoff with its own `content`
payload, or a native example with its own `items` payload, must have a
`SOURCE.json` covering every retained payload file. Symlinked examples
reuse the inventory of the original payload.
Use `source_files` for imported originals and their projections, with the
original locator and digest and the published path and digest. Use
`published_files` entries with `public_path` and `public_sha256` for
authored or derived payloads whose source provenance is already recorded
elsewhere in the entry. Refresh the archive's promotion inventory when
changing its payload. Include exact versions, active
backend evidence, source revision or file digests, measurement units,
experimental conditions and uncertainty. Label transformed evidence and
record affected dependencies or omissions. Distinguish native acceptance,
forced acceptance, synthetic inputs, CPU archive checks and measured
serving results.

### Multi-file experiment records

For an experiment documented across several files, keep the original
`provenance.run_ids`, `source_records` (Knowledge aliases) and a nonempty
`source_files` array. Record each repository-relative `path`, Git `revision`,
`lines` or field selector, original file `sha256` and, for an unredacted
path, `path_sha256` of the UTF-8 path. A Knowledge alias names the PR and
its row, such as `pr23-DC9`; keep prose about related rows in the
description or comparator. Use an empty `source_records` list if no
Knowledge alias exists. In the recovery inventory, list the source's
`run_ids` in order, joined with a comma and a space, in the `run` field.
For an identifying path, publish a portable alias, set `path_redacted: true`
and omit `path_sha256`: a digest of a short host, cluster or job name is
reversed by enumerating candidates. Mark the same alias in a Handoff
`SOURCE.json` row with `source_path_redacted: true` and no
`source_path_sha256`, and in a `content/result.json` source locator with
`path_redacted: true`. Keep the original path in the private source review.
Contributor, maintainer and site names in source paths are published as the
neutral aliases `contributor`, `maintainer`, `cluster-a` and `cluster-b`
(`cluster_a` and `cluster_b` next to an underscore), and site mount points as
`/shared`, `/mnt/scratch` and `/apps`. Such a path does not resolve at its
revision, including in `knowledge_source_path` and `original_source_path`
provenance, digest-only `SOURCE.json` rows and `revision:path` citations in
prose: identify the original by its recorded content digest.
Before publication, run `python3 utils/check_wiki.py --sources <checkout>`
against the authorized checkout. It checks each unredacted path, content
digest and line selector and resolves each alias by its content digest at
the recorded revision. The public validator checks formats and redaction
markers only.

Record the comparator, scope and quality evidence. Use `handoff_status`
of `canonical` for a reused Handoff, `reconstructable` for an original
execution projected into the Wiki, or `missing` if no public projection
exists. A projection alone does not promise a runnable deployment.
A report may describe several arms. Bind each accepted observation to
the Handoff for that specific comparison, or use the recovery inventory
if only a different arm or diagnostic is available. Reuse the existing
experience ID for the same practice across ledgers. A second citation
does not earn another rating.

## 4. Reuse and extend Tasks and Workflows

Check existing Tasks for the same purpose, input contract, procedure,
output and validation before adding a new one. Extend examples, parameters
or implementation when the existing contract can support the new case.
Design parameterized deployment Tasks to be reused by several optimization
solutions.

Keep Task instructions procedural. Define how to execute the operation,
what to produce and how to verify its artifact. List substitutable
approaches in **Similar tasks** and complementary operations, inputs or
consumers in **Related tasks**.

Index every known eligible and applicable Handoff in **Examples and handoffs**.
All native examples bundled under `assets/examples/` require a canonical
Handoff reference there. Supply a golden example for a reusable Tool
when evidence exists. A simple Tool without a native template may declare
`**Simple tool**` in its example section with the reason for that exception.

Prefer a small set of reusable diagnostic Tasks that report observations
for many bottleneck investigations. Use the
[diagnostic observation contract](tasks/diagnostic-observations.md)
to define the measurement boundary, method, population, result and
limitations. For example, queue residence and request trace analysis can
inform several prefill, decode, transfer, capacity and rank-balance
diagnoses.

A Workflow reuses formal Task identities and defines the relationships and
decision logic between operations. Preserve required execution order,
acceptance and re-entry conditions. A native Workflow maps every local
closure to the corresponding canonical Task IDs through `task-links.json`.
Use a decision leaf for iterative branching within a native DAG. The
shared serving optimization Workflow can select different hypotheses and
candidate actions after each experiment.

## 5. Extend the Graph through solution-owned records

Maintain one shared Graph for all supported model families and layouts.
Author one relationship JSON for each concrete solution and primary cause.
A parameterized Task or a Workflow implements the action.

The core relationship is `<diagnostic Task, cause, solution>`. Reuse the
stable cause ID and consistent cause title for all solutions to that
cause. The cause description and observed signals can retain their
relevant context per solution. A relationship can link several diagnostic
Tasks, a diagnostic can inform several causes, and a cause can have
several candidate solutions.

For each relationship, preserve the following information:

- Observable signs and the diagnostic Task IDs, measurements and
  discriminating conditions for assessing the cause.
- Concrete action Task or Workflow, actual qualified parameters,
  mechanism, applicable model, engine, deployment, workload and stage.
- Verification, relevant controls, limitations, dependencies and concise
  pitfalls that affect the validated solution.
- Original Handoff references or source-qualified observations, resolving
  to the admitted evidence and individual experience records.

When the same action addresses two distinct causes, maintain two
relationships with their respective diagnostic evidence and scope. Reuse
an existing relationship when adding a relevant experience of the same
action and cause. Keep individual configurations and evidence boundaries
with each experience. Maintain the source locator and original evidence
identity through the source-review ledgers or retained Handoff
payload. Cite the source row ID for ledger references and the exact heading
for Markdown sources. Every admitted experience has a matching qualified
source-disposition record. Keep matching result and context text synchronized
in the source ledger and relationship. Supporting observations may be
associated with multiple relevant relationships; additional independent
proofs may support one experience. Experience IDs are read from the
`experiences` array, so the action identity uses only the actual action
parameters, independently of the number of accumulated experiences.

Publish a relationship when it has an actual qualifying positive
experience. The Agent may use the Graph to choose several candidates,
collect additional diagnostics, or investigate new hypotheses on its own.
Add new solutions to the public Graph after qualifying their evidence.

## 6. Apply tags

Use `agent_sys_type:handoff` for evidence and `agent_sys_type:task`
for a Task, Tool or Workflow. Add one or more `main_propose` tags when the
entry covers the corresponding activity.

| Value | Use |
| --- | --- |
| `analysis` | Read or derive traces, distributions, queue or comparison evidence. |
| `e2e` | Configure, run or compare a real serving workload. |
| `inprocess` | Build or run a bounded model or operator harness. |
| `auxiliary` | Set up, check, package, index or report evidence. |
| `kernel-forge` | Prepare, tune, qualify or integrate an operator replacement. |

Apply `role:diagnostic` to Tasks supplying discriminating observations
for Graph relationships. The role tag enables discovery across runnable
native Tasks and direct Tool procedures.

Add [context tags](tags.md) for the actual model, attention mechanism, MoE
structure, main kernel, engine, hardware, workload, deployment, objective,
stage, bottleneck, method and applicable quality scope. Use the
experimental context for each rated experience. Preserve an analogy or
unverified transfer to another context as a hypothesis in the working
review, pending applicable evidence there.

## 7. Record individual experiences

An experience rating evaluates a particular practical application of a
solution. Its sign expresses the recommendation direction and its
absolute value expresses the strength.

| Score | Meaning |
| --- | --- |
| 3 | Strongly recommended. |
| 2 | Useful. |
| 1 | Appears useful. |
| 0 | Neutral or inconclusive observed outcome. |
| -1 | Appears unhelpful. |
| -2 | Materially unhelpful. |
| -3 | Strongly discouraged. |

The working interpretation of zero is an observed experience with no
clear recommendation in either direction.

Keep each experience separate, including multiple experiences with the
same score. Record its unique ID within the relationship, score,
context, actual outcome, qualification, limitations and source. Link the
corresponding Handoff when one is available. A factual source-qualified
record can supply evidence when a standalone Handoff is unavailable.

The [three-operator overlay relationship](graph/routes/dsv41-three-op-overlay.json)
illustrates separate repeated ratings linked to a shared Handoff. The
[concurrency sweep relationship](graph/routes/serving-concurrency-bracket.json)
illustrates separate source-qualified records. Both use the
[relationship schema](graph/route.schema.json).

The shared experience-data format retains the -3 through 3 scale for
internal assessment and source review. The public admission validator
requires every published relationship to have at least one individually
qualifying positive experience and rejects nonpositive or unverified
public records. Check the underlying experiment and correctness
independently of the numeric score. Overall ranking is a consumer
operation.

## 8. Validate and publish each increment

Use versioned formats with stable IDs and declared relationships.
Document compatibility implications and provide a migration or explicit
interpretation of existing records when extending the data schema.

From the Wiki directory, regenerate and check the Graph and canonical
entry catalogs.

```sh
python3 utils/route.py build-index
python3 utils/route.py check
python3 utils/check_wiki.py
python3 -m pytest -q utils/tests
```

With the authorized source checkout at hand, run `check_wiki.py` with
`--sources <checkout>` as well (see
[Multi-file experiment records](#multi-file-experiment-records)).

The builder regenerates `graph/index.json`, `graph/coverage.md` and
`handoffs/INDEX.md`. Tag lookup through `utils/find.py` reads the current
authored pages and Graph records at query time. Update the authored Task
and Workflow catalogs, model navigation pages, source disposition ledgers
and each Workflow's `task-links.json` when their underlying entries change.
During PR review, assess the exclusion table. Refresh the overview diagram
with `python3 overview/render.py` and verify it with
`python3 overview/render.py --check`. Use `graph/coverage.md` for the
canonical counts. Remove the temporary exclusion table before publication.

The required lint job runs `check_wiki.py` whenever it runs: for code,
Agent System files including documentation, and `examples/`. A change
limited to other documentation (`manual/`, other Markdown files, the root
`LICENSE`) skips lint, so a Wiki link into it is checked by the next run.
The separate Agent System suite covers execution and export. CI runs it as
`python -m pytest tests` from `agent_sys`, and it also collects the
Wiki-local `utils/tests` diagnostic and ledger suite through
`tests/tools/test_inference_wiki_utils_suite.py`.
The documentation check follows relative Markdown links, references and images
in authored Wiki pages, including bundled example READMEs. Use Markdown links
inside the repository. It skips symlinked pages and the payload files under
`items/` and `handoffs/_pd-archive/`, which the `SOURCE.json` inventories and
the archive promotion ledger pin by checksum.

The checks verify the published record schemas, positive-evidence rating
rules, Task and Handoff references, source-ledger identities, canonical
entry templates, tags, workflow closure mappings, adoption history,
generated index consistency, the published artifact checksums declared
in source manifests, source ledgers and the archive promotion ledger, and
the bundled inputs that archive and Task example commands name. Run
the same checks on a fresh export of the tracked release tree; archived
logs and source directories can match generic Git ignore patterns. Use
[the native export and inspect instructions](README.md#export-and-inspect-native-packages)
for each changed native package. Inspect and show the resulting ASTK
package and exercise the applicable validator using representative
available evidence.

Conduct semantic review alongside structural validation:

- Compare each admitted claim, its precise cause and action, and each
  individual experience with the original source. Review the measurement,
  correctness requirements and applicable context.
- Check that examples and reusable Tasks retain the required execution,
  reproduction, output and acceptance evidence.
- Inspect documentation links, actual source scope, publication hygiene
  and exclusion dispositions. The structural checkers supplement this
  review with schema and reference validation.
- Regenerate current indexes and coverage. Record unresolved classification
  and eligibility questions in the private source review and the temporary
  exclusion table for the PR.

After the source review is complete, prepend a new UTC cutoff to
[versions.json](versions.json) with the complete set of currently adopted PR
numbers. Add PRs that contributed selected material and retire a PR number
only when its adopted material has been withdrawn. The entry's `original_sources`
pins each adopted set of original experiment records at the reviewed
revision, as a `source` label and a `revision`; the checker requires the current entry to pin
exactly the revisions that the ledgers' `source_files` cite. Entries
without the field predate Git-pinned original sources. Keep the adopted PRs
in the ledgers' `source_reviews` or record provenance. When withdrawing one,
remove its active citations and add a `retirements` row to the relevant
source ledger with `pr`, the new snapshot's `timestamp`, the PR's reviewed
`revision` and a nonempty `reason`. The checker reconciles every drop against
these decisions. It rejects a retirement while a source ledger or `SOURCE.json`
still cites that revision or names that PR. Preserve earlier
entries as history. Documentation-only updates keep the last completed
source-review cutoff so that a later incremental extraction can still
find new source changes.

## 9. Explicit requirements

Every contribution must meet these requirements; review checks each one.

1. **Descriptive Handoff titles.** The H1 title of a Handoff README says in
   plain words what the Handoff shows: the model, the engine or component,
   and the operation, measurement or diagnosis, as stated in its own Purpose
   and Results. Do not use the directory slug, a run code or an arm label as
   the title; keep such identifiers in the body. For example, write "DeepSeek-V4.1
   Flash vLLM K39 C1152 serving score and native output checks", not
   "dsv41 k39 f05 serving".
