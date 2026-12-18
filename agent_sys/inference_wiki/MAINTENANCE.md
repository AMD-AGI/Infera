# Incremental Wiki maintenance protocol

This protocol governs the Wiki architecture. The existing source inventory, experiment records, and earlier revision entries are review inputs. Apply the same contracts to converted material and new contributions.

The maintenance objective is a rigorous, extensible knowledge structure with flexible use by agents. Each revision should improve the preserved evidence, reusable task procedures, or routing knowledge. Contributors should be able to reproduce the review and understand how each accepted claim follows from its source.

## Public release eligibility

Review the full source evidence before assigning a public disposition.
Admit an optimization only when an executed experiment demonstrates an
effective improvement in its stated target and satisfies the applicable
correctness and quality requirements. Check the actual comparator,
measurement scope, active configuration, repeat coverage and uncertainty.
An exact operator improvement is qualified at the operator boundary; a
serving claim requires qualifying serving evidence. An intervention with
a validated stability or correctness benefit can qualify for that target.
A simulated-acceptance result retains its actual acceptance contract and
applicable independent correctness evidence. Record known measurement
limitations shared by the baseline and candidate, and admit the comparison
only within its original qualified scope.

Keep proven diagnostic, profiling, tool, reporting and auxiliary executions
that demonstrate their intended output. Preserve controls needed for an
admitted comparison. When reviewing bundled experiments, select the
successful arms and necessary controls, record transformations and source
digests, and preserve the complete original packup in its source location.

Withhold ineffective, adverse, invalid, neutral, unverified or inconclusive
optimization actions from the public Wiki. Withhold their standalone
Handoffs, nonpositive ratings and full experimental artifacts. Existing
effective actions can retain concise applicability limits and pitfall
explanations. Record excluded directions and experiments in the temporary
[release exclusion table](review/excluded-optimizations.zh-CN.md) with
identity, subject and reason. Keep the complete evidence privately for
future reconsideration. A contribution from an original authorized
experiment workspace should be reviewed against the same contract as a
Knowledge repository contribution.

## 1. Review the source increment

Start from the latest [adoption ledger](versions.json) entry and its cumulative list of adopted Infera Knowledge PRs. Apply the [source review procedure](workflows/reference/reviewed-evidence.md#find-new-source-material).

1. Record the UTC review cutoff and source references. Compare the last Git revision timestamp of each source file against the previous cutoff. Include changes on main and changes to previously adopted PRs.
2. Examine PRs absent from the adopted list, including open PRs. Review their available material even when their file timestamps precede the cutoff.
3. Check previously held or partially adopted material against its recorded disposition. A PR number identifies a contribution that has supplied selected knowledge. Track the particular adopted and held items in the source review so a later maintainer can revisit them.
4. Inventory the changed source records, their stable identities, and evidence boundaries. Decide which records extend an existing Wiki entry, which supply new entries, and which belong in the review queue. Record the reason for each hold and preserve the source locator.
5. After review, prepend the new UTC cutoff and cumulative adopted PR numbers to the ledger. Preserve earlier entries and carry unresolved dispositions forward.

## 2. Preserve the executed evidence

A Handoff is the product of a particular execution of a task. Preserve the admitted execution's inputs, configurations, interventions, commands, environment, actual outputs, validations, and observed results. A public optimization Handoff preserves the qualifying successful arms and their required controls. A public diagnostic or auxiliary Handoff establishes the observed execution and output contract of its procedure. Preserve excluded trial artifacts privately and record their review disposition.

Create one Handoff for each independently documented execution. An original packup that combines several experiments may remain one Handoff. Distinguish the retained experiments within its public projection and preserve their individual evidence and outcomes. Split an old packup only when the source supports complete independent records and their attribution.

Identify the producing Task when it is known. A source packup may precede the creation of a formal Wiki Task. Preserve it with the available provenance and associate it with a formal Task when one is later created.

Use the common Handoff template, the exact recorded applicability tags, and stable references to the primary evidence. In an analysis Handoff, keep the observations, intermediate artifacts, and outcome of that particular analysis. Place reusable decisions about causes and optimization actions in the Graph. Preserve the scope of historical decisions as part of the original record.

Review public release eligibility, licenses, third-party material, private paths, host details, and credentials before publication. Label transformations and retain source references, measurement units, experiment conditions, and uncertainty. When evidence is unavailable for public release, record the precise omission and the limits of what can be substantiated from the retained material.

## 3. Reuse Tasks and Workflows

Check for an existing Task with the same purpose, input contract, procedure, output contract, and validation before creating one. Extend the relevant examples, parameters, or implementation when its existing contract can support the new case. Design deployment Tasks to serve multiple optimization actions through explicit parameters.

Keep the Task instructions procedural. Define how to execute the work, what to produce, and how to verify the resulting artifact. Keep the related and similar Task references, and index every known eligible and applicable Handoff. A Tool uses the same Task contract. Supply its worked example when evidence exists, with the documented simple-tool exception.

Prefer a small set of reusable diagnostic Tasks that collect and interpret the observations needed for many bottleneck investigations. For example, a queue, trace, and residence-time analysis can contribute evidence to several prefill, decode, transfer, capacity, and load-balance diagnoses. Specify what the measurements mean, how to obtain them consistently, and which output evidence is available for further reasoning.

Reuse formal Task identities in Workflow composition. A specialized Workflow can define a fixed, reproducible sequence. The shared optimization Workflow iterates between execution and data collection, analysis, and the selection of one or more next actions from the Graph. Preserve prerequisite order and validation requirements for any chosen action.

## 4. Extend the Graph through solution-owned route records

Maintain a single shared routing graph for all models and supported inference layouts. Each optimization solution record binds one primary performance-limiting cause to one specific deployment, experiment, or optimization action and its applicable diagnostics. A parameterized Task or a Workflow can implement the action. Use a stable reference to the executable knowledge and record the relevant parameter changes and scope with the solution.

The central relationship is the triple `<diagnostic Task, cause, solution>`. A solution can have multiple diagnostic links, one diagnostic Task can help assess multiple causes, and one cause can have multiple candidate solutions. Register this information with the solution and generate reverse cause and diagnostic lookups from it.

For each solution, retain the observable signatures that discriminate the proposed cause and the diagnosis references, the applicable deployment and workload, the mechanism or reason for considering it, how the action should be validated, and the compatibility constraints, pitfalls, trade-offs, and dependencies established by its evidence. Link the applicable Tasks and Handoffs directly. Preserve the full experimental conditions and measurements in the Handoff.

When the same action addresses two distinct bottlenecks, maintain the two solution relationships with their own diagnostic evidence. Both can refer to the same Task and Handoff where applicable. Reuse an existing solution record when adding relevant evidence about the same action and cause. Record applicability differences with the new evidence, so later users can retrieve each context.

Publish only cause/solution relationships with an actual qualifying positive experiment. Keep plausible untested directions derived from code, upstream reports, or research in the private source review. The agent can investigate them during optimization and contribute them after obtaining qualifying evidence.

A route supplies candidates and evidence for the agent's decision. The agent may perform repeated or additional diagnostics, investigate several candidate causes, test multiple solutions, or pursue a new idea. The Workflow governs the resources, stop condition, and qualification of the chosen result.

## 5. Record individual experience ratings

An experience rating evaluates a particular practical application of a solution to its recorded cause and execution context. Use an integer from -3 through 3. The sign expresses whether the experience supports or discourages the solution, and the absolute value expresses the intensity of that recommendation.

| Score | Meaning |
| --- | --- |
| 3 | Strongly recommended. |
| 2 | Useful. |
| 1 | Appears useful. |
| 0 | Neutral or inconclusive observed outcome. |
| -1 | Appears unhelpful. |
| -2 | Materially unhelpful. |
| -3 | Strongly discouraged. |

The working interpretation of zero is an observed experience with no clear recommendation in either direction. It is distinct from a solution awaiting its first experiment.

Record each experience separately, including multiple experiences with the same score. Each record contains its score and a reference to the Handoff that supplies the evidence. When a Handoff is unavailable, use a factual narrative that preserves the actual attempt, relevant configuration, observed outcome, context, limitations, and source. Identify the rating as an assessment of that experience and preserve the underlying measured values.

The [concurrency sweep relationship](graph/routes/serving-concurrency-bracket.json)
contains complete rating records with repeated scores, practical contexts,
source locators and Handoff references. Follow the
[relationship schema](graph/route.schema.json) when adding experiences.
Keep their IDs unique within the relationship.

The shared rating scale remains -3 through 3 for experience assessment. Public relationships include only individually qualifying positive ratings, and each relationship requires at least one. Check the underlying result and correctness before assigning release eligibility. Record excluded, neutral, negative, and unverified attempts in the private review and the concise public review exclusion table. The public Wiki supplies the admitted individual experience data to future scoring and ranking algorithms.

## 6. Validate and review each increment

Use versioned, machine-readable contracts with stable IDs and declared relationships. The structure should allow additional models, engines, diagnostics, optimization methods, and evidence to enter through the same interfaces. For an extension to the schema, document the compatibility implications and provide a migration or an explicit interpretation of existing entries.

The automated merge checks should verify:

- Required entry fields, template headings, allowed tag and rating formats, and unique stable IDs.
- Every public relationship has qualifying positive experiences. No unverified relationship or nonpositive experience passes the public graph check.
- Resolution of direct references to Tasks, Workflows, Handoffs, and sources.
- One primary cause per solution record, resolvable diagnostic and action references, and consistent generated reverse lookups.
- Complete recording of the source-based dispositions and the applicability of each evidence record.
- Availability of the documented native Task or Workflow package and valid declared input, output, and acceptance contracts.
- Consistency of generated views and source-adoption records with their authored data.

From the Wiki directory, run `python3 utils/route.py build-index`, `python3 utils/route.py check`, and `python3 utils/check_wiki.py`. Export each changed native package, inspect and show it through ASTK, and exercise its acceptance contract with representative available evidence. Regenerate model and source coverage indexes from the same canonical data.

Conduct semantic review separately from structural validation. Compare each distilled claim to its original source, including narrow evidence boundaries, excluded arms and correctness requirements. Preserve the evidence for successful actions, necessary controls and concise applicability cautions. Check that the new records match the intended cause and solution, appropriately reuse existing diagnostic procedures, and preserve the original observations. Review all model families through the same contribution protocol.

Keep material that has unresolved classification or publication questions in the review queue and record its source and reason. Complete the review, regenerate derived indexes, and record the source increment in the adoption ledger. The resulting revision should be reviewable against the preceding version and the source evidence.
