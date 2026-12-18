# Review a completed AgentX experiment

**Tags** `scope:di` `goal:max-tput` `kind:task` `agent_sys_type:task` `main_propose:analysis` `stage:all` `workload:agentic` `method:experiment-review` `method:reporting`

## Purpose

Recover the decision supported by an experiment series. Capture a win, a rejected hypothesis, or a finding whose causal mechanism remains open. Preserve the comparator, uncertainty and incompatible cases.

## Inputs and prerequisites

Point `evidence_dir` at the packup with the original data and source locations. Set `experiment_question` to a specific decision. The task runs on CPU and requires no active deployment.

## Procedure

Export the package as shown below, then run `review_experiment` through the [task runner](../../../tools/skill/agent-sys-task-runner/SKILL.md). Select the matched comparison class only for equal node, measurement regime and load. For an operating-point comparison, keep the changed dimensions, failures, requests and quality conditions alongside the result.

## Outputs and validation

The `agentx_experiment_evidence` handoff records dated sources, arms, comparisons and replay instructions. Its validator checks the replay kit against trusted inputs, checks source and run references, and recomputes means and deltas. The generic validator checks command syntax and artifact hygiene.

## Examples and handoffs

The [Muse public sweep](../../handoffs/pdx-muse-tp4-c58-public-sweep/README.md) demonstrates a colocated operating-point comparison. From the checkout root:

```sh
wiki="$PWD/agent_sys/inference_wiki"
package=$(python3 "$wiki/utils/export_package.py" agentx_experiment_review "${WIKI_WORKSPACE:?set a dedicated workspace outside agent_sys}/agentx_experiment_review")
content="$wiki/handoffs/pdx-muse-tp4-c58-public-sweep/content"
python3 agent_sys/tools/skill/lib/astk.py check --package "${package:?export the task first}" \
  --kind agentx_experiment_evidence --content "$content" \
  --var "evidence_dir=$content" --var "experiment_question=Compare the public C40 and C58 operating points"
```

The [C58 operating-point note](../../handoffs/pdx-muse-tp4-c58-operating-point/README.md) covers the associated host and topology signals.

## Similar tasks

- [Research report](../research_report_task/README.md) when the evidence comes from source, papers or implementations.

## Related tasks

- [Web report](../di_web_report/README.md) presents the checked tables and source links.

## References

[Leaf procedure](assets/review_experiment.task/readme.md) · [Original scaffold plan](plan.task.yaml.txt) · [Serving evidence contract](../../workflows/reference/evidence.md).

[Model casebooks](../../handoffs/by-model/README.md) · [Decision graph](../../graph/README.md).

For regeneration, run `astk scaffold plan.task.yaml.txt DEST --var evidence_dir=PATH --var experiment_question=QUESTION` from this task template directory, with `DEST` outside `agent_sys`. Preserve `readme_sections` and the validator's `summary.schema.json` and `replay_command.sh`. Recheck valid and deliberately incorrect inputs when changing the contract.
