# Attribute live and replayed kernel profiles

**Tags** `scope:di` `scope:aggregated` `goal:max-tput` `kind:task` `stage:d` `stage:p` `bottleneck:kernel` `method:profiling` `agent_sys_type:task` `main_propose:analysis` `role:diagnostic`

## Purpose

Profile at the measured operating point. Join graph-on timings to same-shape eagerly recorded rows. Keep rank visibility, phase identity, profile perturbation, and the ISL and occupancy sweep axes.

## Inputs and prerequisites

Pinned model, image, engine and measured load point; shape/rank roles and MTP phases; a profiler-off baseline and the matching profiler/on or eager attribution arm. Use the same effective dispatch, request mix and graph definition where each measure permits.

## Procedure

From the Infera checkout root, export the task into your
[workspace](../../CONTRIBUTING.md#export-and-inspect-native-packages),
then inspect the exported package with ASTK.

```sh
astk="$PWD/agent_sys/tools/skill/lib/astk.py"
wiki="$PWD/agent_sys/inference_wiki"
package=$(python3 "$wiki/utils/export_package.py" kernel_profiling "${WIKI_WORKSPACE:?set a dedicated workspace outside agent_sys}/kernel_profiling")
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

The native leaf produces kernel profile and decode sweep (`kernel_profile / decode_bench_sweep`). The original validator and its graph permissions govern what is accepted. A seal verifies that output contract. Live GPU or serving claims require the checks and measured comparisons defined in the leaf. Preserve a
[diagnostic observation report](../diagnostic-observations.md) alongside
the native output, including actual profiled rank/phase, graph identity,
load/context and padding, wall-time and kernel-span coverage. Distinguish
total kernel time from exposed elapsed spans and unattributed time.
Use matched-control and graph-on/graph-off scope for causal claims.

## Examples and handoffs

- [kernel-profiling-overview](../../handoffs/glm-5-2/kernel-profiling-overview/README.md). Kernel profiling overview: where to profile (bench vs live), graph-mode attribution via an eager twin, per-phase split, communication share, and what each ROCm profiler can see — decision guide and index. [Package source](assets/examples/kernel-profiling-overview/README.md).
- [profile-decode-side-prefill-shapes](../../handoffs/glm-5-2/profile-decode-side-prefill-shapes/README.md). Decode-side "prefill" shapes: operator shapes and hot-op ranking of TARGET_VERIFY / DRAFT_EXTEND_V2 on the PD decode leg (GLM-5.2). [Package source](assets/examples/profile-decode-side-prefill-shapes/README.md).
- [profile-e2e-live-server](../../handoffs/glm-5-2/profile-e2e-live-server/README.md). E2E profiling on the live PD server: torch/kineto windows, stack sampling, node probes, boundary shims, fault tools, and the verify-graph visibility problem. [Package source](assets/examples/profile-e2e-live-server/README.md).
- [profile-ep8-c256-decode](../../handoffs/glm-5-2/profile-ep8-c256-decode/README.md). Kernel profile: GLM-5.2 decode, TP8 / EP8 / DP-attention, C=256, ISL 70k / OSL 10k (in-process bench). [Package source](assets/examples/profile-ep8-c256-decode/README.md).
- [profile-pr51-50-54-c256](../../handoffs/glm-5-2/profile-pr51-50-54-c256/README.md). Kernel profile: TP8 / EP1 / DP-attention / C=256 decode with three candidate kernel PRs (#51, #50, #54) — backend gate, ceiling, deltas. [Package source](assets/examples/profile-pr51-50-54-c256/README.md).
- [sweep-heterogeneous-isl-batch](../../handoffs/glm-5-2/sweep-heterogeneous-isl-batch/README.md). Heterogeneous-ISL batches in the in-process decode bench: feature, F1-F4 findings, verification runs (GLM-5.2). [Package source](assets/examples/sweep-heterogeneous-isl-batch/README.md).
- [sweep-isl-300k-fraction-c64](../../handoffs/glm-5-2/sweep-isl-300k-fraction-c64/README.md). 300K-ISL fraction sweep at C=64 with the in-process decode bench (GLM-5.2, TP8 / EP1 / DP-attention). [Package source](assets/examples/sweep-isl-300k-fraction-c64/README.md).
- [sweep-isl-500k-fraction-c48](../../handoffs/glm-5-2/sweep-isl-500k-fraction-c48/README.md). 500K-ISL fraction sweep at C=48 (TP8 / EP1 / DP-attention) with the in-process decode bench. [Package source](assets/examples/sweep-isl-500k-fraction-c48/README.md).
- [sweep-tp4-ep4-dpa](../../handoffs/glm-5-2/sweep-tp4-ep4-dpa/README.md). TP4 / EP4 decode sweep, DP attention off vs on, C = 4..24 (in-process decode bench, GLM-5.2). [Package source](assets/examples/sweep-tp4-ep4-dpa/README.md).
- [sweep-tp4-highconc-ep](../../handoffs/glm-5-2/sweep-tp4-highconc-ep/README.md). TP4 / DP-attention high-concurrency decode sweep: EP off (ep1) vs EP on (ep4), C = 64 / 96 / 128 (+ C >= 160 infeasibility). [Package source](assets/examples/sweep-tp4-highconc-ep/README.md).
- [sweep-tp4-noep-dpa](../../handoffs/glm-5-2/sweep-tp4-noep-dpa/README.md). TP4 / EP1 (no expert parallel) / DP-attention decode sweep, C=4..48, with a same-node EP4 control (GLM-5.2, in-process bench). [Package source](assets/examples/sweep-tp4-noep-dpa/README.md).
- [sweep-tp8-ep8-vs-ep1](../../handoffs/glm-5-2/sweep-tp8-ep8-vs-ep1/README.md). TP8 DP-attention decode sweep: EP8 vs EP1 at C=48..320, and its link to the C=256 kernel profiles. [Package source](assets/examples/sweep-tp8-ep8-vs-ep1/README.md).

See the [source notice](../TOOLS.md#source-and-licenses).

- [dsv41-c320-load-shapes](../../handoffs/deepseek-v4-1-flash/dsv41-c320-load-shapes/README.md). Served occupancy and phase shapes from the C320 study.

- Supporting serving handoffs. [decode-step-anatomy](../../handoffs/glm-5-2/decode-step-anatomy/README.md), [kernels](../../handoffs/glm-5-2/kernels/README.md), [misc](../../handoffs/glm-5-2/misc/README.md), [analysis-toolkit](../../handoffs/glm-5-2/analysis-toolkit/README.md), [bottleneck-localization](../../handoffs/glm-5-2/bottleneck-localization/README.md), [measurement-discipline](../../handoffs/glm-5-2/measurement-discipline/README.md).
- [tool-inprocess-step-bench](../../handoffs/glm-5-2/tool-inprocess-step-bench/README.md). Source bench for profiling the live decode shape.

- [Muse TP8 kernel composition](../../handoffs/muse-spark-open/pdx-muse-tp8-kernel-composition/README.md)
  and [Muse TP4 calibrated profile](../../handoffs/muse-spark-open/muse-calibprof-tp4-c40-v180p1/README.md).
  Aggregate serving evidence and source-qualified graph attribution.

## Similar tasks

- [calibprof server profile](../calibprof_server_profile/README.md). Use calibrated capture when graph replay requires attribution to the capture callsite.

## Related tasks

- [decode bench tool build](../decode_bench_tool_build/README.md). Reproduce a real phase for cheaper sweeps.
- [operator workset extraction](../operator_workset_extraction/README.md). Extract timed operators at the live distribution.

## References

Original Infera Knowledge draft task `kernel_profiling`. [Parent brief](assets/main.task/readme.md) · [Leaf contract](assets/kernel_profiling.task/readme.md).

[Profiling methods](../../utils/profiling.md) and [Little's law diagnosis](../queue-residence/README.md).

[DeepSeek-V4.1 Flash C320 decode workflow](../../workflows/dsv41-c320-decode-kernels/README.md).
