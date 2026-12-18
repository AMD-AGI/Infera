# Extract a live-distribution operator workset

**Tags** `scope:di` `goal:max-tput` `kind:task` `stage:d` `bottleneck:kernel` `method:workset-extraction` `agent_sys_type:task` `main_propose:inprocess` `role:diagnostic`

## Purpose

Preserve phase and per-rank decode occupancy when selecting input cases. Check the reference against the production path, and keep the corrected MoE oracle and shape-distribution counterexample.

## Inputs and prerequisites

A live profile with identified operator, phase, rank distribution and timings; engine source and active backend; representative shapes, weights and captured or independently realizable operands. Know which backend serves as the numerical reference, how eager and graph observations differ and whether extraction includes MTP phases.

## Procedure

From the Infera checkout root, export the task into your
[workspace](../../CONTRIBUTING.md#export-and-inspect-native-packages),
then inspect the exported package with ASTK.

```sh
astk="$PWD/agent_sys/tools/skill/lib/astk.py"
wiki="$PWD/agent_sys/inference_wiki"
package=$(python3 "$wiki/utils/export_package.py" operator_workset_extraction "${WIKI_WORKSPACE:?set a dedicated workspace outside agent_sys}/operator_workset_extraction")
python3 "$astk" inspect "${package:?export the task first}" --var model_dir="$MODEL_DIR" --var image="$IMAGE"
python3 "$astk" show "${package:?export the task first}" --var model_dir="$MODEL_DIR" --var image="$IMAGE"
```

Use the [task runner skill](../../../tools/skill/agent-sys-task-runner/SKILL.md)
to prepare and execute the AI leaf. Supply the matching workload, accelerator
allocation and pinned image. Some historical command items refer to pinned
source branches or fixtures whose public availability varies. Use their
recorded dependencies and limits when deciding whether to reproduce or
port the method.

## Outputs and validation

The native leaf produces operator workset (`operator_workset`). The original validator and its graph permissions govern what is accepted. A seal verifies that output contract. Live GPU or serving claims require the checks and measured comparisons defined in the leaf.

## Examples and handoffs

- [workset-glm52-decode](../../handoffs/glm-5-2/workset-glm52-decode/README.md). GLM-5.2 decode operator workset (phase 2): profile -> distribution-weighted operator workset. [Package source](assets/examples/workset-glm52-decode/README.md).
- [dsv41-decode-worksets-kfcap](../../handoffs/deepseek-v4-1-flash/dsv41-decode-worksets-kfcap/README.md). DSv4.1-Flash decode operator worksets (5 ops, real-routing / real-indexer capture kfcap_v3121), SGLang 1.0 nightly PD D engine, MI355X. [Package source](assets/examples/dsv41-decode-worksets-kfcap/README.md).

See the [source notice](../TOOLS.md#source-and-licenses).

- [dsv41-c320-workset-parity](../../handoffs/deepseek-v4-1-flash/dsv41-c320-workset-parity/README.md). Independent real and synthetic case parity evidence.

- Supporting serving handoffs. [decode-step-anatomy](../../handoffs/glm-5-2/decode-step-anatomy/README.md), [custom-ar-garble](../../handoffs/glm-5-2/custom-ar-garble/README.md), [kernels](../../handoffs/glm-5-2/kernels/README.md), [sim-acceptance-waiver](../../handoffs/glm-5-2/sim-acceptance-waiver/README.md), [kf-decode-overlay](../../handoffs/glm-5-2/kf-decode-overlay/README.md), [kf-campaign-fused-indexer](../../handoffs/glm-5-2/kf-campaign-fused-indexer/README.md).

## Similar tasks

- [decode bench tool build](../decode_bench_tool_build/README.md). Build or calibrate the outer/inner replay when the required experiment boundary is missing.

## Related tasks

- [kernel profiling](../kernel_profiling/README.md). Supply matching runtime shapes and graph-on cost.
- [kf kernel optimization](../kf_kernel_optimization/README.md). Consume the sealed workset and preserve its oracle, weights and validators.

## References

Original Infera Knowledge draft task `operator_workset_extraction`. [Parent brief](assets/main.task/readme.md) · [Leaf contract](assets/operator_workset_extraction.task/readme.md).

[Forge readiness](../../utils/forge-readiness.md) and [workset measurement and integration](../../utils/kernel-forge.md).

[DeepSeek-V4.1 Flash C320 decode workflow](../../workflows/dsv41-c320-decode-kernels/README.md).
