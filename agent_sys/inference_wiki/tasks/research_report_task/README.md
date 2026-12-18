# Produce a source-backed research report

**Tags** `scope:di` `goal:max-tput` `kind:task` `agent_sys_type:task` `main_propose:analysis` `stage:all` `method:research` `method:reporting` `method:source-review`

## Purpose

Resolve a decision that depends on independent source files, engine implementations, a paper, or a measured result. Assign three to six source readers and one critic. Keep statements based on reading, execution and inference distinct.

## Inputs and prerequisites

Provide `topic`, `agent_sys_root` and an isolated `scratch_dir` on the approved artifact filesystem. Pin the source revisions. The original example uses an authorized sanitized JSONL sample when studying runtime logs.

## Procedure

Export and inspect from the checkout root, then run `research_topic` through the [task runner](../../../tools/skill/agent-sys-task-runner/SKILL.md) with the same variables.

```sh
wiki="$PWD/agent_sys/inference_wiki"
package=$(python3 "$wiki/utils/export_package.py" research_report_task "${WIKI_WORKSPACE:?set a dedicated workspace outside agent_sys}/research_report_task")
python3 agent_sys/tools/skill/lib/astk.py inspect "${package:?export the task first}" \
  --var "topic=Where are decode preallocation and KV readiness recorded?" \
  --var "agent_sys_root=$PWD/agent_sys" \
  --var "scratch_dir=$WIKI_WORKSPACE/research-scratch"
```

## Outputs and validation

The `research_report` text handoff contains the claims and source locations. The original completeness validator checks the body and minimum length. Its citation validator checks source path resolution at the original threshold. The critic checks whether the cited lines support each claim.

## Examples and handoffs

The original [reader-and-critic workflow example](assets/research_topic.task/research_workflow.example.js) preserves how work was assigned and compared. Replace its checkout path before running it.

The [Muse public sweep](../../handoffs/muse-spark-open/pdx-muse-tp4-c58-public-sweep/README.md) supplies public source tables and replayable arithmetic for a source-backed investigation. It is an output of experiment review. The research package has no preserved sealed `research_report` example in this wiki.

## Similar tasks

- [AgentX experiment review](../agentx_experiment_review/README.md) when the deciding evidence is a completed run series.

## Related tasks

- [Queue residence diagnosis](../queue-residence/README.md) uses the engine queue definitions and code paths collected here.

## References

[Leaf brief](assets/research_topic.task/readme.md) · [Original scaffold plan](plan.task.yaml.txt) · [Model and hardware research](../../utils/model-and-hardware.md).
