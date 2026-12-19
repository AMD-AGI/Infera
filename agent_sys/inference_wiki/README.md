# Inference E2E Speedup Wiki

**Tags** `scope:di` `goal:max-tput` `kind:wiki` `stage:all` `workload:agentic`

This is the starting point for inference performance optimization with
Agent System, primarily for disaggregated prefill and decode serving under
an agentic workload. Establish the target metric, resource budget, goodput
and quality requirements, then use measured bottlenecks to choose the
next experiment.

The public Wiki provides reusable Tasks and Workflows, qualified Handoffs,
and a shared Graph of experimentally demonstrated effective solutions. Each
record preserves its applicable model, engine, deployment and evidence
scope. The local Wiki is usable with the Infera checkout. Connecting a
private knowledge repository is optional for using the public collection.

## Start here

Choose the path that matches what you already have. Users and agents are
also encouraged to explore the Wiki directly through its Task, Handoff,
Workflow and Graph catalogs, and to discover relevant entries using the
[tag system](tags.md). Follow the links and relationships that suit your
own investigation.

| Your goal | Start with | What you get |
| --- | --- | --- |
| Optimize a model from scratch | [Start a serving optimization](#start-a-serving-optimization) | Intake, environment checks, baseline, diagnosis and repeated optimization until the agreed stop condition. |
| Find a bottleneck from an existing AgentX run, trace or metrics | [Diagnose an existing run](#diagnose-an-existing-run) | Reusable diagnostic Tasks and observations for assessing candidate causes. |
| Find interventions for a known cause | [Find candidate solutions](#find-candidate-solutions) | Every matching documented solution, with applicable diagnostics, parameters, verification and individual evidence. |
| Reproduce a known deployment, experiment or tool operation | [Reuse a Task or Handoff](#reuse-a-task-or-handoff) | Model-specific run evidence, reproduction procedures and native package export. |
| Accelerate decode kernels | [C320 decode-kernel workflow](workflows/dsv41-c320-decode-kernels/README.md) and [profiling and kernel tool catalog](tasks/TOOLS.md) | Serving shape extraction, profiling, in-process checks, worksets, KernelForge and AKLR qualification. |
| Add knowledge or review an update | [Contribute and maintain](#contribute-and-maintain) | Contribution protocol, release eligibility, source review, validation and version history. |

## Start a serving optimization

For a Claude Code / Agent System session, give the agent the model,
workload, optimization goal and available resources, and direct it to this
README and the [serving optimization workflow](workflows/serving-optimization/README.md).

1. Confirm the Agent System installation using the
   [installation instructions](../README.md#1-install), then run
   [tooling preflight](tasks/tooling-preflight/README.md) in the intended
   execution environment.
2. Follow the [startup and intake procedure](workflows/serving-optimization/procedure.md)
   to agree on the model, engine, hardware, workload, target metric,
   goodput constraints, budget, artifact locations and stopping condition.
   Prepare the workspace and the [instructions and mission templates](prompts/README.md)
   after the initial research and plan.
3. Export the native `serving-optimization` Workflow using its
   [package-specific instructions](workflows/serving-optimization/README.md#inputs-and-prerequisites).
   Supply the agreed mission and checkout path, then execute it with the
   [Agent System task runner](../tools/skill/agent-sys-task-runner/SKILL.md).
4. Establish a comparable profiler-off baseline, locate the throughput
   frontier, run the relevant diagnostics, select promising solutions and
   iterate. Use inexpensive smoke and needle checks during iteration and
   qualify milestone and final results using the [serving validation policy](workflows/reference/validation.md).

The workflow manages the optimization loop. An Agent may investigate
several candidate causes, run additional diagnostic Tasks, and select
one or more feasible solutions within the mission budget.

## Diagnose an existing run

Use the run's actual model, engine, deployment, workload and measurement
window to select the diagnostic procedure.

| Available evidence or suspected issue | Diagnostic Task |
| --- | --- |
| AgentX request exports, scheduler logs, context or batch distributions | [Trace analysis](tasks/trace-analysis/README.md) |
| P/D queue populations, preallocation, KV transfer waits or rank imbalance | [Queue residence and Little's Law](tasks/queue-residence/README.md) |
| GPU idle, graph replay, kernel hotspots or exposed collectives | [Kernel profiling](tasks/kernel_profiling/README.md) and [calibrated server profiling](tasks/calibprof_server_profile/README.md) |
| RDMA capability, rail/GID mapping, Mooncake or GEM registration | [RDMA diagnostics](tasks/rdma-mooncake/README.md) |
| A previous comparison whose effect or scope needs review | [AgentX experiment review](tasks/agentx_experiment_review/README.md) |

From the Infera checkout root, discover diagnostic Tasks through the
`role:diagnostic` tag or the Graph's context-aware diagnostic lookup.

```sh
wiki="$PWD/agent_sys/inference_wiki"
python3 "$wiki/utils/find.py" agent_sys_type:task role:diagnostic
python3 "$wiki/utils/route.py" diagnostics --tag stage:d
python3 "$wiki/utils/route.py" causes --tag stage:d --tag bottleneck:capacity
```

Read the selected Task's inputs, actual observation procedure and example
Handoffs. Follow the [diagnostic observation contract](tasks/diagnostic-observations.md)
to preserve the measured quantities, their populations and limitations.
The Agent uses observations and the Graph's discriminating conditions to
evaluate candidate causes.

Diagnostic methods accumulate and improve through practice. Users and
agents are encouraged to apply their own expertise and independent
diagnostic methods, and to contribute new methods or refine existing
diagnostic Tasks based on measured evidence. Follow the
[maintenance and contribution guide](MAINTENANCE.md) when sharing improvements.

## Find candidate solutions

A Graph relationship binds a concrete solution to its target cause and
one or more diagnostic Tasks. A cause can have multiple qualified
solutions, sharing the same executable Task with different settings.

For example, look up the documented Decode MoE communication cause:

```sh
wiki="$PWD/agent_sys/inference_wiki"
python3 "$wiki/utils/route.py" candidates --cause decode-moe-collective-traffic
python3 "$wiki/utils/route.py" show moe-custom-allgather-reduce-scatter
```

The candidate query returns the matching AITER AG/RS, packed FP4 dispatch
and MegaMoeTP relationships. Read each relationship's actual diagnostic
conditions, intervention, context, verification, pitfalls and individual
experience records. Select candidates based on the evidence, compatibility,
expected benefit and experiment cost.

Use the [Graph reference](graph/README.md) for additional filters, JSON
output, stable IDs and reverse lookups.

## Reuse a Task or Handoff

- [Task and Tool catalog](tasks/README.md) lists the reusable procedures and
  the native packages or direct tools implementing them. Each Task identifies
  its input, procedure, output and validation, with eligible examples.
- [Handoff catalog by model](handoffs/INDEX.md) is the index of actual
  qualified experimental and diagnostic evidence. A Handoff preserves
  the execution scope, configuration, result, and reproduction material.
- [Workflow catalog](workflows/README.md) lists the reusable multi-task
  optimization methodologies and their execution relationships.
- [Tag reference](tags.md) explains model, engine, hardware, layout,
  stage, architecture, bottleneck and method filters.

Resolve stable IDs and find examples by applicability:

```sh
wiki="$PWD/agent_sys/inference_wiki"
python3 "$wiki/utils/route.py" task queue-residence
python3 "$wiki/utils/route.py" handoff dcp-pack-fix
python3 "$wiki/utils/find.py" agent_sys_type:handoff model:muse-spark-open
```

### Export and inspect native packages

Runnable Wiki Tasks and Workflows store their native specifications as
`*.yaml.in` templates. The exporter materializes the standard
`main.yaml`, step specs and package assets in a fresh destination
outside `agent_sys`.

Set `WIKI_WORKSPACE` to an existing absolute directory on an approved
artifact filesystem. Choose a new output directory for each independent
export. This CPU-only example exports the Web report Task and inspects
its native package without dispatching any leaves.

```sh
wiki="$PWD/agent_sys/inference_wiki"
astk="$PWD/agent_sys/tools/skill/lib/astk.py"
package=$(python3 "$wiki/utils/export_package.py" di_web_report "${WIKI_WORKSPACE:?set an approved workspace outside agent_sys}/di_web_report")
python3 "$astk" inspect "${package:?export the task first}"
python3 "$astk" show "${package:?export the task first}"
```

Follow the [Web report Task](tasks/di_web_report/README.md) for the complete
worked CPU example. Other native packages declare their required model,
runtime, mission, checkout and benchmark variables on their own pages.
Use the exported package with the [task runner](../tools/skill/agent-sys-task-runner/SKILL.md)
and its documented variables. Tool procedures without a native template
run directly from the checkout.

## Contribute and maintain

The [design principles](DESIGN.md) define the knowledge architecture.
The [maintenance and contribution guide](MAINTENANCE.md) is the single
authoring, incremental review and merge protocol. Public optimization
knowledge requires an effective measured experiment with applicable
correctness evidence. The collection also preserves necessary controls,
concise applicability conditions, and verified diagnostic or auxiliary
executions.

| Document or resource | What it defines |
| --- | --- |
| [DESIGN.md](DESIGN.md) | Purpose, principles, knowledge contracts, the solution-owned Graph, the optimization loop and the experience-rating protocol. |
| [MAINTENANCE.md](MAINTENANCE.md) | How to review private source increments, admit eligible evidence, author standard entries, update the Graph, apply tags, validate and record a revision. |
| [graph/README.md](graph/README.md) | How to query causes, diagnostic Tasks, solutions and evidence, and how the Graph records and generated indexes are organized. |
| [graph/route.schema.json](graph/route.schema.json) | Machine-readable relationship and experience format. Public admission checks also enforce the positive-evidence rules. |
| [Entry templates](templates/) and [tags.md](tags.md) | Required Handoff, Task and Workflow page structures and the shared retrieval vocabulary. |
| [versions.json](versions.json) and [source review](workflows/reference/reviewed-evidence.md) | Source-review cutoff, cumulative adopted Knowledge PRs and reviewed acquisition scope. |
| [Graph coverage](graph/coverage.md) and [source ledgers](graph/source-coverage/README.md) | Current published entry counts, retained evidence and traceable source identities. |

Material awaiting classification belongs in the [unclassified review queue](unclassified/README.md).
During PR review, the temporary [Chinese inventory](review/README.zh-CN.md),
[relationship diagram](review/relationships.zh-CN.svg) and
[exclusion table](review/excluded-optimizations.zh-CN.md) provide auditing
views of the selected knowledge and excluded source records.
