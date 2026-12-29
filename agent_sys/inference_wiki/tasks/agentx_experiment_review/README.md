# Review a completed AgentX experiment

**Tags** `scope:di` `scope:aggregated` `goal:max-tput` `kind:task` `agent_sys_type:task` `main_propose:analysis` `stage:all` `workload:agentic` `method:experiment-review` `method:reporting` `role:diagnostic`

## Purpose

Recover the decision supported by an experiment series. Capture a win, a rejected hypothesis, or a finding whose causal mechanism remains open. Preserve the comparator, uncertainty and incompatible cases.

## Inputs and prerequisites

Point `evidence_dir` at the packup with the original data and source locations. Set `experiment_question` to a specific decision. The task runs on CPU and requires no active deployment.

## Procedure

Export the package using the commands below, then run `review_experiment` through the [task runner](../../../tools/skill/agent-sys-task-runner/SKILL.md). Select the matched comparison class only for equal node, measurement regime and load. For an operating-point comparison, keep the changed dimensions, failures, requests and quality conditions alongside the result.

```sh
wiki="$PWD/agent_sys/inference_wiki"
astk="$PWD/agent_sys/tools/skill/lib/astk.py"
package=$(python3 "$wiki/utils/export_package.py" agentx_experiment_review "${WIKI_WORKSPACE:?set a dedicated workspace outside agent_sys}/agentx_experiment_review")
python3 "$astk" inspect "$package" --var evidence_dir="$EVIDENCE_DIR" --var experiment_question="$EXPERIMENT_QUESTION"
```

For historical or new small-effect comparisons, recover the actual job/node
and GPU identities, run order, effective configuration, workload and score
window. Mark the first run after allocation or preemption and preserve its
warmup status. Establish the local A/A repeat spread. Use same-node A/B or
A/B/A controls, preferably order-balanced repetitions. A bracket of warmed
controls supports an average or time-interpolated reference; separate the
observed control drift and the treatment delta. Split a mixed change into
additional arms and keep each control distinct.

The [portable comparison replay](../../utils/compare_measurements.py) reads
one JSON object. Its nonempty `boundary` object records the score `unit`,
changed dimensions, workload and qualification boundary. Each `cohorts`
entry is one declared homogeneous cohort with a unique `id`, a `context`
and its `arms` in measured order. Each arm has a physical run `id`, an
`arm` of `A` (control) or `B` (candidate), a positive measured `score`,
`prewarmed` and `valid` flags and an optional measured `midpoint`. The
[warmed MoE A/B/A comparison replay](../../handoffs/deepseek-v4-1-flash/dsv41-moe-aba-comparison-replay/README.md)
retains a complete input in `content/items/comparisons.json`. With `wiki`
set as in the export commands above, run
`python3 -I "$wiki/utils/compare_measurements.py" comparisons.json --json observations.json`.
The output preserves the control spread, excluded arms, bracket estimate,
relative gain range and any available midpoint-based drift. Use component
measurements and independent correctness to judge the recorded comparison.
A comparison interpolates in time only when the candidate and both
bracketing controls have midpoints; otherwise it averages the bracket and
lists the missing midpoints.

## Outputs and validation

The `agentx_experiment_evidence` handoff records dated sources, arms, comparisons and replay instructions. Its validator checks the replay kit against trusted inputs, checks source and run references, and recomputes means and deltas. The generic validator checks command syntax and artifact hygiene.
Use the [diagnostic observation contract](../diagnostic-observations.md)
when reporting scoped comparisons for the shared Graph. Identify the
actual comparison evidence and confounded arms for each causal conclusion,
including untested alternatives. Keep the established native Handoff
contract and source-specific validation limits.

## Examples and handoffs

- [Real vs simulated acceptance; measuring acceptance](../../handoffs/glm-5-2/acceptance-measurement/README.md)
- [Campaign process: idea ranking ledger, adversarial research, debug loop, agent teams, pack-up and upstream](../../handoffs/glm-5-2/campaign-process/README.md)
- [Correctness under performance tuning](../../handoffs/glm-5-2/correctness/README.md)
- [Methodology: tuning flow, measurement discipline, bottleneck localization](../../handoffs/glm-5-2/methodology/README.md)
- [PD-disaggregated serving diagnosis and workflow reference](../../handoffs/glm-5-2/root/README.md)
- [PD-AgentX tuning flow for a new model](../../handoffs/glm-5-2/tuning-flow/README.md)
- [Muse vLLM skip unused all-SWA chunked-context metadata](../../handoffs/muse-spark-open/muse-vllm-exthost-part2-prval/README.md)
- [Muse vLLM CPU host tier at C58](../../handoffs/muse-spark-open/pdx-case-muse-agentx-vllm/README.md)
- [Muse TP4 C56 static EP4 matched comparison](../../handoffs/muse-spark-open/pdx-muse-tp4-c58-operating-point/README.md)
- [Muse accepted public C58 recipe bundle](../../handoffs/muse-spark-open/pdx-muse-tp4-c58-public-sweep/README.md)
- [Muse TP8 SDMA setting removes observed VERIFY slow mode](../../handoffs/muse-spark-open/pdx-muse-tp8-sdma-baseline/README.md)
- [Muse vLLM exact host metadata optimizations](../../handoffs/muse-spark-open/pdx-muse-vllm-exact-prefill/README.md)
- [Muse exact host cache LRU index removes compaction cost](../../handoffs/muse-spark-open/pdx-muse-vllm-host-tier-stalls/README.md)

### Original expert experiment examples

- [DeepSeek-V4.1 Flash warmed MoE A/B/A comparison replay](../../handoffs/deepseek-v4-1-flash/dsv41-moe-aba-comparison-replay/README.md)
- [DeepSeek-V4.1 Flash vLLM PD concurrency sweep with queue and cache accounting](../../handoffs/deepseek-v4-1-flash/dsv41-original-pd-queue-sweep/README.md)
- [DeepSeek-V4.1 Flash vLLM side-by-side same-config A/A spread](../../handoffs/deepseek-v4-1-flash/dsv41-same-config-aa-control/README.md)
- [vLLM P4D4 C152 repeated deployment reproduction](../../handoffs/glm-5-2/vllm-p4d4-c152-reproduction/README.md)
- [GLM-5.2 vLLM acceptance variation across identical quality gates](../../handoffs/glm-5-2/glm-vllm-gate-acceptance-outlier-analysis/README.md)
- [GLM-5.2 SGLang effective concurrency audit of nominal C80 runs](../../handoffs/glm-5-2/glm52-effective-concurrency-alignment/README.md)
- [GLM-5.2 SGLang native GSM8K error attribution against stock controls](../../handoffs/glm-5-2/glm52-native-quality-error-attribution/README.md)

### Qwen3.8-Flash-Next on MI455X

- [Qwen3.8-Flash-Next SGLang admission-192 GPU fault and the QSA continuation-cut alignment fix on MI455X](../../handoffs/qwen-3-8-flash-next/qwen38-qsa-cut-alignment-fix/README.md)
- [Qwen3.8-Flash-Next SGLang hybrid cache checkpoint level 3 against stranded prefix KV on MI455X](../../handoffs/qwen-3-8-flash-next/qwen38-checkpoint-level3/README.md)
- [Qwen3.8-Flash-Next SGLang hyper-connection mix threshold 256 for decode rows on MI455X](../../handoffs/qwen-3-8-flash-next/qwen38-hc-mix-threshold/README.md)
- [Qwen3.8-Flash-Next SGLang prefill-decode interval 8 against 6 under shortest-prefill-first on MI455X](../../handoffs/qwen-3-8-flash-next/qwen38-spf-pdi-scheduling/README.md)
- [Qwen3.8-Flash-Next SGLang shortest-prefill-first ranking with an in-place prompt match and ranking-match reuse on MI455X](../../handoffs/qwen-3-8-flash-next/qwen38-spf-rank-reuse/README.md)
- [Qwen3.8-Flash-Next KernelForge decode kernels on the SGLang fork head (one MI455X, AgentX FAST)](../../handoffs/qwen-3-8-flash-next/qwen38-forge-kernels/README.md)
- [Qwen3.8-Flash-Next SGLang and aiter fork round-3 kernels adopted on one MI455X (AgentX FAST)](../../handoffs/qwen-3-8-flash-next/qwen38-fork-stack-adoption/README.md)
- [Qwen3.8-Flash-Next SGLang AgentX FAST A/B readout protocol with noise, two-signal and KFD-eviction controls on MI455X](../../handoffs/qwen-3-8-flash-next/qwen38-ab-readout-protocol/README.md)

## Similar tasks

- [Research report](../research_report_task/README.md) when the evidence comes from source, papers or implementations.

## Related tasks

- [Web report](../di_web_report/README.md) presents the checked tables and source links.

## References

[Leaf procedure](assets/review_experiment.task/readme.md) · [Original scaffold plan](plan.task.yaml.txt) · [Serving evidence contract](../../workflows/reference/evidence.md).

[Model casebooks](../../handoffs/by-model/README.md) · [Decision graph](../../README.md#find-candidate-solutions).

For regeneration, run `astk scaffold plan.task.yaml.txt DEST --var evidence_dir=PATH --var experiment_question=QUESTION` from this task template directory, with `DEST` outside `agent_sys`. Preserve `readme_sections` and the validator's `summary.schema.json` and `replay_command.sh`. Recheck valid and deliberately incorrect inputs when changing the contract.
