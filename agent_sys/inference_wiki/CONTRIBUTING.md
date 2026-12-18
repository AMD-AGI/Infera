# Use and maintain the Inference E2E Speedup Wiki

The [design principles](DESIGN.md) and [incremental maintenance protocol](MAINTENANCE.md)
define the knowledge contracts, including
the shared routing contract and the experience-rating scale from -3 to 3.
This guide describes the operational entry points and package conventions.

Use a stable ID for every reusable evidence record and task. Keep the original
admitted experiment's conditions, necessary controls and uncertainty. Keep full excluded arms in the original private evidence. A later
experiment can narrow an older result's applicability without erasing it.
Organize the knowledge around decisions a reader or agent can make and link
those decisions to the evidence that justifies them.

## Structure

| Type | Canonical entry | Contract |
| --- | --- | --- |
| Handoff or example | `handoffs/<model>/<id>/README.md` | A completed execution or original source packup, with observations, inputs, commands, results and limits. The page links its primary evidence and producing Task where known. |
| Task or tool | `tasks/<id>/README.md` | One repeatable unit of work, including prerequisites, procedure, validation, similar or related tasks, and known examples. Runnable tasks include a `main.yaml.in` template. Tool pages link to the relevant executable or procedure. |
| Methodology or workflow | `workflows/<id>/README.md` with native `main.yaml.in` | A multi-task Agent Sys package. Its DAG carries typed evidence between leaves. The page describes task relationships, competing explanations, branch criteria and the decisions that reopen an experiment. |
| Knowledge graph | `graph/routes/<id>.json` | One cause and solution relationship, with diagnostic Task references, action, parameters, context, verification, source evidence and individual experience ratings. Reverse lookups are generated. |
| Requirements and prompts | `prompts/` | Concise standing instructions, a mission template and optional system-prompt instructions. |
| Unclassified | `unclassified/` | Temporary review queue. Resolve the category before publication whenever possible. |

Copy the applicable [handoff](templates/handoff.md), [task](templates/task.md)
or [workflow](templates/workflow.md) template. Each entry has one canonical
Wiki Markdown page with its template's level-two headings in order. Use
level-three headings for additional detail and leave unknown sections empty.
Keep native ASTK briefs, source READMEs, code, logs and other evidence in the
linked payload or package assets. Preserve original attribution and label
transformed files. Other entries reuse the canonical page by link.

Put all known corresponding handoff IDs in **Examples and handoffs**. Native
task examples bundled under `assets/examples/` must all appear there. Include
a golden example for reusable tools when evidence exists. A simple sample
tool can declare `**Simple tool**` with its reason in that section instead.
List substitutable approaches in **Similar tasks** and inputs, consumers or
complementary operations in **Related tasks**.

## Tags

Use `agent_sys_type:handoff` for evidence and `agent_sys_type:task` for a task,
tool or workflow. Add one or more `main_propose` tags when the record genuinely
covers the specified activity.

| Value | Use |
| --- | --- |
| `analysis` | Read or derive traces, distributions, queue or comparison evidence. |
| `e2e` | Configure, run or compare a real serving workload. |
| `inprocess` | Build or run a bounded model or operator harness. |
| `auxiliary` | Set up, check, package, index or report evidence. |
| `kernel-forge` | Prepare, tune, qualify or integrate an operator replacement. |

Apply `role:diagnostic` to Tasks that provide observations and discriminating
measurements for the Graph. The role tag supports discovery across both native
Tasks and tool procedures.

Add [context tags](tags.md) for the actual model, engine, workload, deployment,
stage, attention, MoE and main kernel. An arm measured on one engine keeps
that engine. An analogy can point to another engine as a separate hypothesis.

## Find and use knowledge

Use `utils/route.py diagnostics --tag stage:d --tag bottleneck:kernel`
to find reusable diagnostic Tasks. Use `utils/route.py candidates --cause CAUSE`
and `utils/route.py show ID` to inspect candidate solutions and their evidence. Use
`utils/find.py agent_sys_type:handoff main_propose:analysis` to find Wiki pages,
or native ASTK search by task or handoff ID without a configured remote.
Read the scope and artifacts before applying results to another stack.
Compare the task's validation boundary with the mechanism needed in serving.

## Export and inspect native packages

Runnable Wiki tasks and workflows store their native specs as `*.yaml.in`
templates. The exporter writes the standard `main.yaml`, step specs and
package assets into a fresh destination outside `agent_sys`. ASTK resolves
the package variables and loads the exported files normally.

Set `WIKI_WORKSPACE` to an existing absolute directory on your approved
artifact filesystem. Choose a new output path for each independent export.
From the Infera checkout root, this CPU-only example exports and inspects
the Web report task without dispatching leaves.

```sh
wiki="$PWD/agent_sys/inference_wiki"
package=$(python3 "$wiki/utils/export_package.py" di_web_report "$WIKI_WORKSPACE/di_web_report")
python3 agent_sys/tools/skill/lib/astk.py inspect "${package:?export the task first}"
```

Use the same exported path for `astk show`, `astk check --package` or the
[task runner](../tools/skill/agent-sys-task-runner/SKILL.md). The entries
identify any required model paths, images, checkout paths and benchmark
inputs. Read human-facing cross-references in the Wiki checkout and keep
using the explicit checkout or Wiki path when a task needs it at runtime.
Tool procedures without a native template run directly from the checkout.

## Review and merge a contribution

1. Read the latest [source baseline](versions.json) and use the
   [incremental review procedure](workflows/reference/reviewed-evidence.md#find-new-source-material).
   Review pending pull requests explicitly. A PR number records adoption of
   selected material and is independent of the PR's merge state.
2. Select qualifying correct and effective experiments using the [public collection rules](MAINTENANCE.md#public-release-eligibility). Keep their original evidence and necessary controls in a handoff and the reusable procedure in a
   task. Separate native acceptance, forced acceptance, synthetic inputs,
   CPU archive checks and measured serving results. Include exact versions,
   active backend evidence and missing inputs. Audit licenses, site details,
   credentials and third-party artifacts before publishing.
3. Connect examples, sibling tasks and workflows. Build the smallest
   native DAG that preserves required order and evidence. Use a decision
   leaf for iterative branching, and make its stop and re-entry criteria
   explicit. The graph can then link that branch to measured evidence.
4. Regenerate the graph's reverse index with `python3 utils/route.py build-index`
   and validate the routing records with `python3 utils/route.py check`.
   Validate Markdown structure, references and workflow composition with
   `python3 utils/check_wiki.py` from this directory. Export each changed
   native template to a fresh workspace path. Run ASTK inspect and show there,
   and exercise acceptance with a real positive artifact and a representative
   rejected case.
5. Update the temporary exclusion table and coverage audit for withheld material and prepend the next
   timestamp and cumulative adopted PR IDs to `versions.json` after review.
   Preserve older version entries.
