# Inference Wiki architecture and design principles

Start at the [Wiki README](README.md) for navigation and practical usage.
This document defines the Wiki architecture and design principles. The
[maintenance guide](MAINTENANCE.md) governs authoring, review and subsequent
contributions.

## Purpose

The Inference Wiki helps an Agent System improve inference end-to-end
performance under an agreed workload, objective, goodput, quality and
resource budget, primarily in disaggregated serving. Its goals are to reduce
the cost of each experiment, improve the quality of diagnosis and narrow the
space of plausible next experiments. The Wiki supplies reusable practices
and evidence that can grow through independent contributions.

## Core principles

- **Rigorous structure, flexible use.** Use consistent templates, stable
  identifiers, typed references and a common routing contract. Agents may
  select several candidate solutions, repeat a diagnosis, investigate
  additional hypotheses and use external research to guide the next
  measurement. They can choose the lowest-cost valid experiments for their
  actual operating point.
- **Extensibility and maintainability.** Give each piece of knowledge one
  authoritative location and expose reusable links. Extend an existing
  procedure when its execution and output contracts remain applicable.
  Derive reverse indexes from authoritative records. New models, engines,
  architectures, methods and diagnoses can enter through the same protocol.
- **Evidence fidelity.** Preserve the source identity, measurement contract,
  verified result, relevant control, conditions and uncertainty of every
  admitted claim. The precision of a claim follows the precision of its source.
  The original experimental archive remains available for internal review.
- **Effective and correct public knowledge.** Publish optimization actions
  with actual experimentally demonstrated benefit and correctness under the
  applicable acceptance contract. Select only the scoped successful
  experiments, including the controls needed to substantiate the result.
  A positive author rating, proposed mechanism or theoretical advantage is
  insufficient by itself.
- **Applicability and review.** Preserve necessary conditions, coupled settings,
  known limitations and concise pitfall explanations for admitted actions.
  Keep complete unsuccessful, neutral, negative, invalid and unverified
  optimization experiments in the original private evidence collection. The
  temporary release exclusion table prepared during PR review records
  their identities and concise reasons for exclusion.

## Public collection eligibility

The public Wiki is a curated collection of effective, correctness-qualified
optimization knowledge and successful reusable procedures. Admission requires
a real executed experiment, an intelligible measurement boundary and
comparator, a demonstrated improvement in the stated target, and evidence
that the applicable quality and correctness requirements were met.

The target may be serving throughput, latency, capacity, a verified
correctness or stability repair, or an exact operator-level improvement.
An operator test supports the measured operator scope. A historical
simulated-acceptance benchmark supplies evidence within its explicitly
recorded regime when the original agreed gate and applicable independent
correctness checks passed. Preserve known limitations common to the control
and candidate as part of that comparison's scope. When acceptance failed,
the intervention was untested, the effect was neutral or adverse, the outcome
was confounded, or the improvement remains inconclusive, withhold the
optimization claim pending qualifying evidence.

Assess demonstrated improvements at the scope of the intervention. An
effective component, capacity or latency change can qualify when another
stage limits the current end-to-end throughput. Preserve both the measured
benefit and its applicability, including the observed serving outcome.
Review distinct measured results independently when a source research row
combines several mechanisms, outcomes or deployment contexts.

A successful diagnostic, profiling, auxiliary, or reporting task can be
admitted for its verified operation and output; an accepted experiment's
necessary controls are part of its evidence. An original bundled packup may
be projected to its successful arms and necessary controls with provenance
and transformation recorded. Trial selection never changes the original
source archive. Preserve concise applicability conditions and pitfall
explanations in an admitted solution, even when another configuration
performed poorly. The review table records excluded optimization directions
and experiments by identifier, subject and reason.

## Knowledge types

| Type | Canonical entry | Role and contract |
| --- | --- | --- |
| Handoff / Example | `handoffs/<model>/<id>/README.md` | The smallest practical evidence unit, normally one task execution, with inputs, execution or reproduction material, observed result, output examples, validation and limits. A bundled source packup can retain its qualifying arms and necessary controls together, preserving their individual conditions and results. |
| Task | `tasks/<id>/README.md` | A repeatable unit of work with a defined purpose, inputs, steps, output contract, acceptance criteria and eligible examples. Tool tasks supply a reusable tool or its operation. Diagnostic tasks define a reproducible way to obtain and interpret measurements and produce the specified observations. |
| Workflow | `workflows/<id>/README.md` | A Task that composes several tasks and expresses their execution relationships, analysis and decisions. It may describe a fixed sequence for a particular optimization scenario or a loop that consults the shared Graph. |
| Graph | `graph/routes/<id>.json` | The shared structured knowledge of why one task result or suspected bottleneck makes another task or optimization solution relevant. Each authoritative record binds one solution to its target cause and diagnostic methods, with contextual evidence. |
| Requirements and prompts | [`prompts/`](prompts/README.md) | Standing operating rules, mission templates and system-prompt guidance for the running agent and its teammates. |
| Unclassified | [`unclassified/`](unclassified/README.md) | Temporary review queue for material awaiting classification. |

An example and a handoff are the same knowledge type. Each is the product
of a formal Task or a practical operation whose Task has yet to be formalized.
Use the producing Task reference whenever it is known. Record the actual
operation and output contract when a corresponding formal Task is absent.
Published Handoffs show eligible successful experiments, their required
controls, or verified diagnostic and auxiliary execution within their
measured conditions. Their outputs demonstrate what execution and acceptance look like in practice.
Use the Graph and Workflow for transferable optimization reasoning.

Task instructions concentrate on how the operation is performed. For
analysis work, they specify how to collect, calculate, check and report
evidence. The association between that evidence, a potential bottleneck and
a candidate solution belongs to the graph. This allows the same diagnostic
Task to serve many optimization decisions.

The canonical handoff, task and workflow pages use their respective
templates. Tool and Workflow entries both carry `agent_sys_type:task`.
Use `agent_sys_type:handoff` for examples and a `main_propose` tag for
analysis, end-to-end runs, in-process runs, auxiliary work or KernelForge.
Diagnostic Tasks also carry `role:diagnostic` and use the shared
[diagnostic observation contract](tasks/diagnostic-observations.md) to
report measured signals, context and limitations. Native Tasks and
Workflows provide a `main.yaml.in` template. Native Workflows also
declare the Tasks used by their closures in `task-links.json`.

Use [context tags](tags.md), including model, attention, MoE, main kernel,
engine, deployment, P/D role and relevant bottleneck, where supported by
the content. Organize the example collection under the recorded model ID.
Use the `multi-model` directory and individual model tags when evidence
spans models. Keep one canonical entry per Handoff and link all known
eligible, applicable examples from the Task entry.

## Graph contract

The task nodes consist of executable deployment, experiment and
optimization procedures, plus other procedures such as diagnostics and
reporting. The shared Graph primarily captures the relationships between
those tasks. A Workflow executes the tasks and uses the Graph to decide
which connections to follow.

The core relationship is the triple
**diagnostic method, cause, solution**. Its authoring unit is
the solution and its associated cause. A cause is the performance-limiting
mechanism that a solution is intended to address. Each public relationship
carries a qualified positive result within its observed applicability and
evidence boundary. During a new investigation, the relevant cause remains a
candidate until current measurements support it. Observable signals can
arise from multiple causes and supply evidence for distinguishing them.
A cause can have several candidate solutions and diagnostic methods. One
diagnostic method can support diagnoses for several causes.

A solution entry refers to a Task or Workflow and specifies its relevant
parameters, configuration change or implementation action. Multiple
solutions can reuse the same parameterized DI deployment Task. When the
same action addresses two distinct causes, retain two graph relationships
with their own applicability and evidence. Each relationship shares the
appropriate executable Task and original Handoff references.

Author one relationship per JSON file in `graph/routes/`. Relationships
addressing the same cause share its stable `cause.id` and title while keeping
their context-specific signals, diagnostic references and evidence. Generate
reverse lookups from these records. Use the stable cause
and relationship IDs for durable references.

The action parameters identify the concrete solution independently of its
accumulated experience ratings. Experience IDs are stored in `experiences`.
Each accepted experience corresponds to a qualified source-ledger record.
Several source records can substantiate one experience, and diagnostic
observations can independently support multiple relationships.

The following fields define the information contract. The versioned
[relationship schema](graph/route.schema.json) specifies their shared
structural format. The Wiki's release validator adds public admission
constraints and cross-reference checks. The
[Graph reference](README.md#contribute-and-validate) identifies the
validation commands and generated views.

| Field | Meaning |
| --- | --- |
| Stable relationship ID | The identity of the solution and target cause binding across Wiki revisions. |
| Cause | A reusable cause identifier, its performance-limiting mechanism and scope, and the observable signs that can support or weaken that explanation in this context. |
| Solution | The referenced Task or Workflow, concrete inputs or changes, the mechanism, expected effect and the procedure for confirming that the change engaged. |
| Diagnostics | References to one or more reusable diagnostic Tasks and the relevant observations, signs or discriminating measurements produced by each. |
| Applicability and tags | The relevant workload, model, engine, architecture, layout, stage, device, goal and operating regime. |
| Verification and limitations | Controls and readout needed to verify the solution, coupled settings, known pitfalls, important alternatives and applicability limits. |
| Evidence | Original Handoff references or source-qualified experience records with measurements, conditions and verdicts. `evidence:handoff-missing` identifies a qualified measured experience whose original deployment or complete Handoff remains unavailable. The recovery inventory preserves its evidence gaps. |
| Quality | Individual positive empirical ratings admitted through the public collection eligibility rule. The underlying rating format remains an integer from -3 to 3. |

The solution owns its cause relationship. Record the details of the
applicability and verification alongside that relationship, using references
to the reusable diagnostic and executable Tasks. Maintain the reverse lookup
of causes, diagnostic methods and candidate solutions as a generated view
over the authoring records. New contributions use the same relationship
contract across all models and serving layouts.

Every admitted experiment retains its original identity and source locator.
When a source packup combines arms, the public projection preserves the
successful arms and required controls. The private record preserves the
complete historical experiment, and the review table records withheld arms.

## Optimization loop

```mermaid
flowchart TD
    A[Run deployment or experiment] --> B[Record actual results and measurements]
    B --> C[Execute relevant diagnostic tasks]
    C --> D[Consult shared graph for matching causes and solutions]
    D --> E[Select one or more promising next experiments]
    E --> A
    D --> F[Collect additional evidence]
    F --> C
```

The main serving Workflow runs an experiment, collects results, diagnoses
the binding stage and consults the shared graph. It can use its own initial
analysis to identify candidate causes and invoke the most relevant
diagnostic tasks. Prefer a small set of reusable diagnostic methods that
support many causes. For example, queue-state, residence-time and request
trace analysis can inform several prefill, decode, transfer and load-balance
diagnoses.

Present the Agent with the matching candidate solutions and their evidence.
The Agent can pursue several candidates, revise hypotheses and collect
additional data based on cost, applicability and the current mission.
After a stack change, collect the observations needed for the next
diagnosis. The mission defines the goal, budget and termination criteria.
A specialized Workflow can use a fixed Task sequence, with the same
Task and Handoff contracts.

## Quality and experience rating

Each rating evaluates the use of a particular solution in a particular
practical experience. Use one independent record per experience, linked to
a Handoff or accompanied by a factual description of the experience if a
standalone Handoff is absent. Keep its model, engine, deployment,
measurement and comparison context accessible. Multiple experiences with
the same integer score remain distinct records.

| Score | Meaning |
| ---: | --- |
| 3 | Strongly recommended in the observed context. |
| 2 | Useful in the observed context. |
| 1 | Apparent positive effect, with tentative supporting evidence. |
| 0 | An actual experience with no clear recommendation tendency, including neutral or inconclusive results. |
| -1 | Apparent negative effect, with tentative supporting evidence. |
| -2 | Detrimental or practically disadvantageous in the observed context. |
| -3 | Strongly discouraged in the observed context. |

Use the sign for recommendation direction and the magnitude for strength.
This scale is the shared experience-data protocol, including internal
working records and source review. Public Graph relationships require at
least one qualifying positive experience and publish positive experiences
only. A score of 1 can represent a measured, correctness-qualified effect
with narrow scope or limited repeat coverage; the release decision considers
the underlying measurements and uncertainty independently of the score.
An untested idea or a nonpositive experience remains in the private source
review. The public Graph keeps concise applicable pitfalls and exclusions
are identified in the review table.

The Wiki's data-provider contract stores individual ratings and their
supporting evidence. Algorithms that compute an overall rating, rank
candidates or aggregate experiences are consumer-side concerns. Preserve
the individual data needed for future calculation and interpretation.

## Protocol and growth

The [maintenance guide](MAINTENANCE.md) defines the reproducible steps
for reviewing material, classifying and extending entries, connecting
evidence and graph relationships, and validating a contribution. Keep
content identifiers independent of source row order. Evolution of the
schema should be documented and compatible references preserved during
migration. The repository's structural checks and semantic review together
enforce integrity and evidence fidelity.
