# Inference Wiki architecture and design principles

This document defines the agreed architecture for the next Wiki revision.
The [maintenance protocol](MAINTENANCE.md) governs conversion of the existing
collection and subsequent contributions.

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
- **Evidence fidelity.** Preserve original conditions, measurements, controls,
  results, failed arms, source identity and uncertainty. Each distilled claim
  can be traced back to its supporting evidence. The precision of a claim
  follows the precision of its source.
- **Evidence-backed decisions.** Record the applicability, benefits, risks
  and uncertain points of a solution. Support independent positive, negative
  and inconclusive experiences. An untested proposal can enter the graph
  with the explicit `unverified_by_experiment` quality tag and its proposed
  diagnostic and verification procedure.

## Knowledge types

| Type | Role and contract |
| --- | --- |
| Handoff / Example | The atomic practical evidence of a task execution, with inputs, execution or reproduction material, observed result, output examples, validation and limits. A source packup containing several experiments can retain them together with their individual conditions and results indexed inside that handoff. |
| Task | A repeatable unit of work with a defined purpose, inputs, steps, output contract, acceptance criteria and relevant examples. Tool tasks supply a reusable tool or its operation. Diagnostic tasks define a reproducible way to obtain and interpret measurements and produce the specified observations. |
| Workflow | A Task that composes several tasks and expresses their execution relationships, analysis and decisions. It may describe a fixed sequence for a particular optimization scenario or a loop that consults the shared graph. |
| Graph | The shared, structured knowledge of why one task result or suspected bottleneck makes another task or optimization solution relevant. Its authoritative entries bind a solution to its target cause and diagnostic methods, with contextual evidence. |

An example and a handoff are the same knowledge type. Each is the product
of a formal Task or a practical operation whose Task has yet to be formalized.
Use the producing Task reference whenever it is known. Record the actual
operation and output contract when a corresponding formal Task is absent.
Handoffs can show successful execution, valid negative comparisons and
observed diagnostic conclusions within their measured conditions. Their
outputs demonstrate what execution and acceptance look like in practice.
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
Use [context tags](tags.md), including model, attention, MoE, main kernel,
engine, deployment, P/D role and relevant bottleneck, where supported by
the content. Organize the example collection by model, using model tags
for entries that span models. Keep one canonical entry per Handoff and
link all known applicable examples from the Task entry.

## Graph contract

The task nodes consist of executable deployment, experiment and
optimization procedures, plus other procedures such as diagnostics and
reporting. The shared Graph primarily captures the relationships between
those tasks. A Workflow executes the tasks and uses the Graph to decide
which connections to follow.

The core relationship is the triple
**diagnostic method, cause, solution**. Its authoring unit is
the solution and its associated cause. A cause is the performance-limiting
mechanism that a solution is intended to address. A cause may be a
hypothesis under investigation or an explanation supported by evidence.
Observable signals can arise from multiple causes and supply evidence
for distinguishing them. A cause can have several
candidate solutions. A cause can also have several diagnostic methods.
One diagnostic method can support diagnoses for several causes.

A solution entry refers to a Task or Workflow and specifies its relevant
parameters, configuration change or implementation action. Multiple
solutions can reuse the same parameterized DI deployment Task. When the
same action addresses two distinct causes, retain two graph relationships
with their own applicability and evidence. Each relationship shares the
appropriate executable Task and original Handoff references.

The following fields define the information contract. Their serialization
can be implemented consistently with the Wiki's versioned schema.

| Field | Meaning |
| --- | --- |
| Stable relationship ID | The identity of the solution and target cause binding across Wiki revisions. |
| Cause | A reusable cause identifier, its performance-limiting mechanism and scope, and the observable signs that can support or weaken that explanation in this context. |
| Solution | The referenced Task or Workflow, concrete inputs or changes, the mechanism, expected effect and the procedure for confirming that the change engaged. |
| Diagnostics | References to one or more reusable diagnostic Tasks and the relevant observations, signs or discriminating measurements produced by each. |
| Applicability and tags | The relevant workload, model, engine, architecture, layout, stage, device, goal and operating regime. |
| Verification and limitations | Controls and readout needed to verify the solution, coupled settings, known pitfalls, important alternatives and applicability limits. |
| Evidence | Original Handoff references or source-qualified experience records with measurements, conditions and verdicts. |
| Quality | Individual empirical ratings and the unverified-experiment marker when applicable. |

The solution owns its cause relationship. Record the details of the
applicability and verification alongside that relationship, using references
to the reusable diagnostic and executable Tasks. Maintain the reverse lookup
of causes, diagnostic methods and candidate solutions as a generated view
over the authoring records. New contributions use the same relationship
contract across all models and serving layouts.

A historical experiment row retains its place in the evidence of the
corresponding Handoff and can be referenced precisely from a graph entry.
Preserve trial identifiers and source locators when a source packup combines
multiple arms. The historical record serves as evidence for the associated
optimization decision.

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
Retain the factual observation and the reasons for the assessment. A
positive operator-level result and an unfavorable serving result can both
be recorded at their respective scopes. An untested idea carries the
`unverified_by_experiment` tag. Record its origin, applicability hypothesis
and verification procedure. Update the quality marker as experimental
evidence is acquired.

The Wiki's data-provider contract stores individual ratings and their
supporting evidence. Algorithms that compute an overall rating, rank
candidates or aggregate experiences are consumer-side concerns. Preserve
the individual data needed for future calculation and interpretation.

## Protocol and growth

The [maintenance protocol](MAINTENANCE.md) defines the reproducible steps
for reviewing material, classifying and extending entries, connecting
evidence and graph relationships, and validating a contribution. Keep
content identifiers independent of source row order. Evolution of the
schema should be documented and compatible references preserved during
migration. The repository's structural checks and semantic review together
enforce integrity and evidence fidelity.
