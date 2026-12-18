# Retune GEMM configurations and test engagement

**Tags** `scope:di` `goal:max-tput` `kind:task` `stage:p` `stage:d` `bottleneck:kernel` `method:gemm-tuning` `agent_sys_type:task` `main_propose:kernel-forge`

## Purpose

Preserve the exact-M decode and padded-M prefill branches. Trace actual table lookup in the shipped image, calibrate tuning cost against operator share, then compare repeated serving baselines with the mounted candidate.

## Inputs and prerequisites

Pinned image, engine and weights, the serving operating point, actual GEMM dispatch and candidate configuration lookup keys. Obtain GPU allocation, backend/tuner support, a stable baseline and representative shape coverage before sweeping.

## Procedure

From the Infera checkout root, export the task into your
[workspace](../../CONTRIBUTING.md#export-and-inspect-native-packages),
then inspect the exported package with ASTK.

```sh
astk="$PWD/agent_sys/tools/skill/lib/astk.py"
wiki="$PWD/agent_sys/inference_wiki"
package=$(python3 "$wiki/utils/export_package.py" gemm_retune "${WIKI_WORKSPACE:?set a dedicated workspace outside agent_sys}/gemm_retune")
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

The native leaf produces gEMM configuration handoff (`gemm_tuned_configs`). The original validator and its graph permissions govern what is accepted. A seal verifies that output contract. Live GPU or serving claims require the checks and measured comparisons defined in the leaf.

## Examples and handoffs

- [gemm-retune-decode](../../handoffs/glm-5-2/gemm-retune-decode/README.md). Decode GEMM retune from live-log fallbacks (aiter BF16 a16w16): csv #1 75 shapes +0.9 %, csv #2 49 FP8-draft shapes neutral. [Package source](assets/examples/gemm-retune-decode/README.md).
- [gemm-retune-prefill-bucketed](../../handoffs/glm-5-2/gemm-retune-prefill-bucketed/README.md). Prefill GEMM retune by padded-M buckets: 3,523 untuned exact-M shapes -> 38 gl=1 tuner rows (GLM-5.2, plan, not run). [Package source](assets/examples/gemm-retune-prefill-bucketed/README.md).
- [dsv41-gemm-retune-nightly](../../handoffs/deepseek-v4-1-flash/dsv41-gemm-retune-nightly/README.md). DSv4.1-Flash PD decode GEMM retune on SGLang 1.0 nightly (aiter Triton MXFP8 W32X32 tiles, MI355X): no step gain, REJECTED. [Package source](assets/examples/dsv41-gemm-retune-nightly/README.md).

See the [source notice](../TOOLS.md#source-and-licenses).

- Supporting serving handoffs. [aiter-gemm-retune](../../handoffs/glm-5-2/aiter-gemm-retune/README.md), [measurement-discipline](../../handoffs/glm-5-2/measurement-discipline/README.md), [decode-step-anatomy](../../handoffs/glm-5-2/decode-step-anatomy/README.md).

## Similar tasks

- [kf kernel optimization](../kf_kernel_optimization/README.md). Choose code search when the production table cannot address the bound kernel.

## Related tasks

- [kernel profiling](../kernel_profiling/README.md). Harvest graph-on hot shapes and separate decode exact-M cases from padded prefill.
- [agentx experiment review](../agentx_experiment_review/README.md). Check deployment attribution and classify a null or rejected A/B.

## References

Original Infera Knowledge draft task `gemm_retune`. [Parent brief](assets/main.task/readme.md) · [Leaf contract](assets/gemm_retune.task/readme.md).

[Graph relationships](../../graph/README.md).
