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
scope. Whenever Agent System engages, use this public Wiki as the primary
knowledge source. If a private Infera Knowledge repository is configured and
allowed, consult it alongside the Wiki for recent and informal supplementary
knowledge. The Wiki is usable independently with the Infera checkout.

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
| Accelerate decode kernels | [End-to-end decode kernel optimization](workflows/decode-kernel-optimization/README.md) and [profiling and kernel tool catalog](tasks/TOOLS.md) | Serving shape extraction, profiling, in-process checks, worksets, KernelForge and AKLR qualification. |
| Add knowledge or review an update | [Contribute and maintain](#contribute-and-maintain) | Contribution protocol, release eligibility, source review, validation and version history. |

The [source recovery inventory](graph/missing-handoffs.json) lists qualified
measured experiences whose original deployment record or full Handoff is
unavailable. Their `evidence:handoff-missing` tag is searchable in the Graph,
and `route.py show` prints each such experience's inventory record.
Recheck applicability and reproduce the relevant measurements before applying
these source-qualified results to a new deployment.

## Knowledge sources and project settings

To disable private Knowledge access for a project, add the following to its
Claude Code `.claude/settings.json` (or personal project
`.claude/settings.local.json`), preserving other settings.

```json
{
  "env": {
    "INFERA_AGENT_SYS_PRIVATE_KNOWLEDGE": "disabled"
  }
}
```

A session can also disable private Knowledge through Claude Code
`--settings` or an inherited environment variable. A disabled project or
session policy prohibits private lookup, including browsing an existing
clone or syncing, and suppresses setup and backup offers. The Wiki remains
the primary source. For a direct session-level user instruction, record the
restriction in the mission, propagate it to every teammate and use the
disabled policy for each ASTK invocation.

See the [Agent System knowledge policy](../tools/skill/README.md#knowledge-sources-and-private-knowledge-policy)
for the session command, effective-policy check and local-only retrieval.

## Start a serving optimization

For a Claude Code / Agent System session, give the agent the model,
workload, optimization goal and available resources, and direct it to this
README and the [serving optimization workflow](workflows/serving-optimization/README.md).

1. Confirm the Agent System installation using the
   [installation instructions](../README.md#1-install).
2. Follow the [startup and intake procedure](workflows/serving-optimization/procedure.md)
   to agree on the model, engine, hardware, workload, target metric,
   goodput constraints, budget, artifact locations and stopping condition.
   After research and planning, run the
   [workspace and task-book initializer](prompts/README.md#initialize-the-workspace-and-task-book)
   to materialize the instructions and mission. Fill and read both files, then
   run [tooling preflight](tasks/tooling-preflight/README.md) in the intended
   execution environment. Configure [O11y mission refresh](prompts/README.md#refresh-the-mission-every-20-minutes)
   for an active fleet.
3. Export the native `serving-optimization` Workflow using its
   [package-specific instructions](workflows/serving-optimization/README.md#inputs-and-prerequisites).
   Supply the agreed mission and checkout path, then execute it with the
   [Agent System task runner](../tools/skill/agent-sys-task-runner/SKILL.md).
4. Establish a comparable profiler-off baseline, locate the throughput
   frontier, run the relevant diagnostics, select promising solutions and
   iterate. Use inexpensive smoke and needle checks during iteration and
   qualify milestone and final results using the [serving validation policy](workflows/reference/validation.md).

The workflow manages the optimization loop. An agent may investigate
several candidate causes, run additional diagnostic Tasks, and select
one or more feasible solutions within the mission budget. Recollect
observations when the binding stage changes.

## Diagnose an existing run

Use the run's actual model, engine, deployment, workload and measurement
window to select the diagnostic procedure.

| Available evidence or suspected issue | Diagnostic Task |
| --- | --- |
| AgentX request exports, scheduler logs, context or batch distributions | [Trace analysis](tasks/trace-analysis/README.md) |
| vLLM AIPerf server CSV, sampled worker counters or rank-local step logs | [Queue residence](tasks/queue-residence/README.md) and [step analysis](tasks/trace-analysis/README.md#per-step-cadence-and-load-matching) |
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
python3 "$wiki/utils/route.py" candidates --tag evidence:handoff-missing
```

Read the selected Task's inputs, actual observation procedure and example
Handoffs. Follow the [diagnostic observation contract](tasks/diagnostic-observations.md)
to preserve the measured quantities, their populations and limitations.
The Agent uses observations and the Graph's discriminating conditions to
evaluate candidate causes.

The original GLM-5.2 and DeepSeek-V4.1 Flash expert experiments include
replayable [PD queue and step observations](handoffs/deepseek-v4-1-flash/dsv41-k39-trace-step-replay/README.md),
[same-node comparison analysis](handoffs/deepseek-v4-1-flash/dsv41-moe-aba-comparison-replay/README.md),
[SGLang joined request diagnosis](handoffs/glm-5-2/glm52-pd-residence-c80-c112-closure/README.md),
and [actual GPU trace interval attribution](handoffs/glm-5-2/glm-sglmain-actual-gpu-span-analysis/README.md).
Use the [Tool catalog](tasks/TOOLS.md) for their reusable operations and
source-specific measurement boundaries.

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

The candidate query returns every relationship recorded for that cause,
including the AITER AG/RS, packed FP4 dispatch, MegaMoeTP and DeepSeek-V4.1
vLLM FP8 combine relationships. Read each relationship's actual diagnostic
conditions, intervention, context, verification, pitfalls and individual
experience records. Select candidates based on the evidence, compatibility,
expected benefit and experiment cost.

Filter Graph relationships by applicable context and evidence.

```sh
wiki="$PWD/agent_sys/inference_wiki"
python3 "$wiki/utils/route.py" causes --tag model:glm-5-2
python3 "$wiki/utils/route.py" candidates --cause decode-moe-collective-traffic --tag stage:d
python3 "$wiki/utils/route.py" candidates --handoff dcp-pack-fix
python3 "$wiki/utils/route.py" candidates --tag model:muse-spark-open
python3 "$wiki/utils/route.py" candidates --tag model:deepseek-v4-1-flash
```

- Repeated `--cause` options match any specified cause ID. Repeated
  `--tag` options require all specified relationship tags.
- Use `--query` for case-insensitive relationship text search, `--diagnostic`
  for relationships referencing a diagnostic Task, and `--handoff` for
  relationships supported by a Handoff.
- Add `--json` to `candidates` or `show` for complete relationship records,
  or to `causes` or `diagnostics` for grouped results.
- The lookup returns matches in stable ID order. Agents assess each
  candidate's applicability, evidence and ratings. The general `find.py`
  tool also exposes `kind:route` and `cause:<id>` search tags.

## Reuse a Task or Handoff

- [Task and Tool catalog](tasks/README.md) lists the reusable procedures and
  the native packages or direct tools implementing them. Each Task identifies
  its input, procedure, output and validation, with eligible examples.
- [Handoff catalog by model](handoffs/INDEX.md) is the index of actual
  qualified experimental and diagnostic evidence. A Handoff preserves
  the execution scope, configuration, result, and reproduction material.
- The public [vLLM GLM-5.2 P4D4 deployment kit](../../examples/vllm_p4d4_glm5.2/README.md)
  includes a runnable disaggregated recipe and KV registration instructions.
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

Read the relevant Handoff's actual measurement and reproduction scope,
including simulated acceptance, external measurements, operating-point
changes and uncertainty.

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

## Graph records and generated views

| Location | Purpose |
| --- | --- |
| [route.schema.json](graph/route.schema.json) | Versioned structural contract for one solution, one target cause, diagnostics, evidence and individual experience records. |
| [routes/](graph/routes/) | Authoritative solution-owned relationships, one JSON file per stable relationship ID. |
| [index.json](graph/index.json) | Generated path lookup `routes` and reverse lookups `by_cause`, `by_diagnostic_task`, `by_solution_task`, `by_handoff` and `by_tag`. |
| [source-coverage/](graph/source-coverage/) | Authored source-disposition ledgers for retained evidence and supporting observations, with links to corresponding relationships. |
| [missing-handoffs.json](graph/missing-handoffs.json) | Authored recovery inventory for each experience tagged `evidence:handoff-missing`: original run, surviving source, missing material and the locations checked. `route.py show` prints the matching record. |
| [coverage.md](graph/coverage.md) | Generated counts of canonical entries, relationships, distinct causes, individual experiences, model contexts and retained source dispositions. |
| [Handoff index](handoffs/INDEX.md) | Generated list of canonical Handoffs by model context. |

Relationships addressing the same cause share a stable `cause.id` and
`cause.title`. Their diagnostic observations and context-specific evidence
remain in the individual relationship records. Use semantic IDs in links
and lookup commands. Diagram labels can change when the inventory is regenerated.

The schema supports scores from -3 to 3 and unverified drafts. Public
relationships require one or more experimentally verified, correctness-qualified
experiences, all scored +1 to +3, and exclude `unverified_by_experiment`
tags. See the [public release eligibility rules](MAINTENANCE.md#public-release-eligibility).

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
| [Graph records and generated views](#graph-records-and-generated-views) | Relationship records, reverse indexes, stable IDs and evidence scope. |
| [graph/route.schema.json](graph/route.schema.json) | Machine-readable relationship and experience format. Public admission checks also enforce the positive-evidence rules. |
| [Entry templates](templates/) and [tags.md](tags.md) | Required Handoff, Task and Workflow page structures and the shared retrieval vocabulary. |
| [versions.json](versions.json) and [source review](workflows/reference/reviewed-evidence.md) | Source-review cutoff, current adopted Knowledge PR snapshot and reviewed acquisition scope. |
| [Graph coverage](graph/coverage.md) and [source ledgers](graph/source-coverage/README.md) | Current published entry counts, retained evidence and traceable source identities. |

Material awaiting classification belongs in the [unclassified review queue](unclassified/README.md).
The [overview diagram](overview/relationships.svg) ([zh-CN](overview/relationships.zh-CN.svg))
draws the actual Workflow, Task and Handoff references and every Graph
relationship. From the checkout root, refresh both files with
`python3 agent_sys/inference_wiki/overview/render.py` and verify them with
`python3 agent_sys/inference_wiki/overview/render.py --check`.

### Contribute and validate

Reuse existing Tasks and causes, give new relationships stable semantic
IDs, and record each individual experience with its source locator.
From the Infera checkout root, regenerate and validate the Wiki after
updating canonical entries.

```sh
python3 agent_sys/inference_wiki/utils/route.py build-index
python3 agent_sys/inference_wiki/utils/route.py check
python3 agent_sys/inference_wiki/utils/check_wiki.py
```

`build-index` regenerates the Graph index, coverage and Handoff catalog.
Follow the [maintenance and contribution guide](MAINTENANCE.md#8-validate-and-publish-each-increment)
for semantic evidence review, validation and publishing.

## License

The Inference Wiki is licensed under the [Apache License 2.0](LICENSE).
Retained source excerpts and historical artifacts preserve their applicable
upstream licenses and attribution. See [NOTICE](NOTICE).
