# Optimize serving throughput under a goodput constraint

**Tags** `scope:di` `goal:max-tput` `kind:workflow` `agent_sys_type:task` `main_propose:e2e` `stage:p` `stage:d` `stage:kv` `stage:router` `method:intake` `method:sweep` `method:experiment-loop` `method:goodput`

## Purpose

Run a model-neutral serving optimization with an explicit workload, resource
budget, measurement boundary and stopping rule. Start from an admissible
baseline and keep the best verified result. The primary use case is
prefill/decode disaggregation under a closed-loop agentic workload.

## Inputs and prerequisites

Gather the model and engine revision, deployment and available hardware,
workload, target metric, latency and goodput constraints, budget, placement,
configuration and artifact locations. Record the mission and approved runtimes.
Use [tooling preflight](../../tasks/tooling-preflight/README.md) in the launch
environment and choose an eligible starting point using the
[full procedure](procedure.md). Reachable model weights and serving allocations
remain site inputs. Before exporting and running the native package, perform the
[workspace and task-book initialization](../../prompts/README.md#initialize-the-workspace-and-task-book), fill the mission, and read both resulting instruction files. Configure
[O11y mission refresh](../../prompts/README.md#refresh-the-mission-every-20-minutes)
for the active main fleet when available.

From the Infera checkout root, export the native package to your workspace,
then inspect its resolved handoff graph. Supply `MISSION_FILE` as an absolute path to the agreed mission
and ensure it is the same path recorded as `task_book` in an active fleet. Run through the [Agent System task runner](../../../tools/skill/agent-sys-task-runner/SKILL.md)
with the same variables.

```sh
astk="$PWD/agent_sys/tools/skill/lib/astk.py"
wiki="$PWD/agent_sys/inference_wiki"
package=$(python3 "$wiki/utils/export_package.py" serving-optimization "${WIKI_WORKSPACE:?set a dedicated workspace outside agent_sys}/serving-optimization")
python3 "$astk" show "${package:?export the workflow first}" --var "mission_file=$MISSION_FILE" --var "infera_checkout=$PWD"
python3 "$astk" inspect "${package:?export the workflow first}" --var "mission_file=$MISSION_FILE" --var "infera_checkout=$PWD"
```

## Task graph

| Native phase | Required input | Output |
| --- | --- | --- |
| [Establish the baseline](assets/establish_baseline.task/readme.md) | Agreed mission, live platform and starting recipe | `serving_baseline` with an eligible score, noise, workload, smoke and initial bottleneck |
| [Optimize in repeated rounds](assets/optimize_serving.task/readme.md) | Accepted `serving_baseline` | `serving_tuning_evidence` with tested and rejected alternatives, selected incumbent and stop reason |
| [Qualify the final stack](assets/qualify_serving.task/readme.md) | Accepted baseline and tuning evidence | `serving_qualification` with qualification or recorded reason why no stack qualified |

The [native DAG template](main.yaml.in) advances through three gates. Repetition takes
place inside `optimize_serving` so that every round can choose a different
hypothesis. The same worktree keeps deployment, decisions and source artifacts
available across rounds. Native handoffs carry the accepted records between
leaves. The [Task composition](task-links.json) links each native leaf
to reusable Wiki Task IDs. Native ASTK closure names identify the local
phase adapters and their inputs/outputs. The canonical Task instructions
and examples supply the reusable operations.

## Analysis and decisions

Experiment, analyze, choose a possible direction, optimize, then repeat the
experiment. Each execution uses the contract of [serving-experiment](../../tasks/serving-experiment/README.md)
and subsequent diagnosis reuses [trace analysis](../../tasks/trace-analysis/README.md),
[queue residence](../../tasks/queue-residence/README.md) and other relevant
diagnostic Tasks. Form several plausible causes from the actual role,
observations and measurement boundary. Consult the [Graph](../../README.md#find-candidate-solutions)
for diagnostics and each candidate cause.

```sh
python3 "$wiki/utils/route.py" diagnostics --tag stage:d
python3 "$wiki/utils/route.py" candidates --cause "$CAUSE" --tag stage:d
python3 "$wiki/utils/route.py" show "$RELATIONSHIP_ID"
```

Choose one or more candidate experiments using the linked evidence,
diagnostic uncertainty, compatibility and cost. Select, repeat or combine
diagnostic methods as the evidence warrants, and include independently
derived hypotheses and candidate actions in the same experiment loop.
Use the shortest valid
test to prove dispatch and compare against a matched control. Re-sweep
after meaningful layout or capacity changes and return to diagnosis when
the bottleneck moves. The
[decision loop and verdict table](procedure.md#5-repeat-the-experiment-and-optimization-loop)
describe follow-up actions for every outcome.

## Outputs and validation

The native package exposes `serving_qualification` as its terminal handoff.
The baseline and tuning evidence remain available internally and can be
packed separately. The [record format](assets/record-format.md) and native
CPU validators check the evidence contract and stated verdicts.

Keep routine change checks to [curl and needle](../../tasks/serving-smoke/README.md).
At selected milestones and at the end, apply the
[strict validation policy](../reference/validation.md), independent
measurement and scope-specific correctness. Save separately any results
collected with forced speculative acceptance. Review and publish approved
evidence with the existing handoff skill.

## Examples and handoffs

The [GLM-5.2 C104 writeback quota study](../../handoffs/glm-5-2/hicache-backup-quota-c104/README.md)
provides the [native baseline and tuning records](assets/examples/hicache-backup-quota-c104/README.md)
from a repeated control and an accepted intermediate optimization round.
The archived timing uses simulated acceptance and a separate native gate;
new final qualification requires the strict validation in this Workflow.
Review the source scope before reusing the measurements.

- [Muse public sweep](../../handoffs/muse-spark-open/pdx-muse-tp4-c58-public-sweep/README.md)
  shows a bounded operating-point comparison and its replayable result.
- [vLLM P4D4 C152 repeated deployment reproduction](../../handoffs/glm-5-2/vllm-p4d4-c152-reproduction/README.md)
  preserves the original effective GLM-5.2 recipe (variant C1) and its quality boundary.
- [GLM-5.2 SGLang PD stage residence closure at C80 and C112](../../handoffs/glm-5-2/glm52-pd-residence-c80-c112-closure/README.md)
  and [GLM-5.2 vLLM per-role queue and residence closure with Little's law](../../handoffs/glm-5-2/glm-vllm-rank-queue-little-law/README.md)
  demonstrate reusable PD localization.
- [DeepSeek-V4.1 Flash vLLM PD concurrency sweep with queue and cache accounting](../../handoffs/deepseek-v4-1-flash/dsv41-original-pd-queue-sweep/README.md)
  and [DeepSeek-V4.1 Flash vLLM K39 score, queue and step replay](../../handoffs/deepseek-v4-1-flash/dsv41-k39-trace-step-replay/README.md)
  demonstrate score, queue and component analysis.
- [DeepSeek-V4.1 Flash warmed MoE A/B/A comparison replay](../../handoffs/deepseek-v4-1-flash/dsv41-moe-aba-comparison-replay/README.md)
  demonstrates a small-component comparison with actual control drift.

## Similar workflows

- [End-to-end decode kernel optimization](../decode-kernel-optimization/README.md)
  expands the kernel-bound decode branch into a specific workset and serving verification workflow.

## Related tasks

- [Single serving experiment](../../tasks/serving-experiment/README.md) supplies the execution record.
- [Trace analysis](../../tasks/trace-analysis/README.md) derives request and scheduler observations.
- [Queue diagnosis](../../tasks/queue-residence/README.md) and
  [RDMA/GEM diagnostics](../../tasks/rdma-mooncake/README.md) separate
  queue wait from wire or registration failure.
- [Profiling, workset and Forge tasks](../../tasks/TOOLS.md) supply
  measured tools for the branch isolated by diagnosis.
- [Experiment review](../../tasks/agentx_experiment_review/README.md)
  checks comparisons and evidence before packup.

## References

[Procedure](procedure.md) · [Measurement and evidence](../reference/evidence.md) ·
[Source review](../reference/reviewed-evidence.md) · [Operating prompts](../../prompts/README.md).
