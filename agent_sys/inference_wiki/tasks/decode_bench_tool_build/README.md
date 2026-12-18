# Build and calibrate decode bench tools

**Tags** `scope:di` `goal:max-tput` `kind:task` `stage:d` `bottleneck:kernel` `method:decode-bench` `agent_sys_type:task` `main_propose:inprocess`

## Purpose

Keep the original comparison between fake-input, per-operator and in-process step measurements. Preserve scheduler behavior, local shapes, measured phase mix and the real-server equivalence gate.

## Inputs and prerequisites

Pinned model, image, engine source and live deployment context, plus the target phase and hypothesis. Obtain rank-local shapes and graph, MTP, KV, routing and occupancy details from a live observation. Confirm the chosen tool boundary contains the operation before porting it.

## Procedure

From the Infera checkout root, export the task into your
[workspace](../../CONTRIBUTING.md#export-and-inspect-native-packages),
then inspect the exported package with ASTK.

```sh
astk="$PWD/agent_sys/tools/skill/lib/astk.py"
wiki="$PWD/agent_sys/inference_wiki"
package=$(python3 "$wiki/utils/export_package.py" decode_bench_tool_build "${WIKI_WORKSPACE:?set a dedicated workspace outside agent_sys}/decode_bench_tool_build")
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

The native leaf produces decode bench tool (`decode_bench_tool`). The original validator and its graph permissions govern what is accepted. A seal verifies that output contract. Live GPU or serving claims require the checks and measured comparisons defined in the leaf.

## Examples and handoffs

- [decode-bench-tools-overview](../../handoffs/glm-5-2/decode-bench-tools-overview/README.md). Decode bench / profiling tools: which of the three tool families answers which question (overview). [Package source](assets/examples/decode-bench-tools-overview/README.md).
- [tool-fake-input-decode](../../handoffs/glm-5-2/tool-fake-input-decode/README.md). Tool 1: fake-input decode through the real SGLang server (fake KV transfer backend + `--fake-prefill` client). [Package source](assets/examples/tool-fake-input-decode/README.md).
- [tool-inprocess-step-bench](../../handoffs/glm-5-2/tool-inprocess-step-bench/README.md). Tool 3: in-process whole-step decode bench (TpModelWorker + EAGLEWorkerV2, synthetic KV, simulated acceptance). [Package source](assets/examples/tool-inprocess-step-bench/README.md).
- [tool-perop-microbench](../../handoffs/glm-5-2/tool-perop-microbench/README.md). Tool 2: per-operator decode/prefill micro-bench inside SGLang (a teammate's, AKLR repo) — second-hand, code-read only. [Package source](assets/examples/tool-perop-microbench/README.md).
- [dsv41-decode-bench-tool-nightly](../../handoffs/deepseek-v4-1-flash/dsv41-decode-bench-tool-nightly/README.md). DSv4.1-Flash decode bench tools (tool3 whole-step, tool2 per-op) ported to SGLang 1.0 nightly 5d521f0d2a, MI355X. [Package source](assets/examples/dsv41-decode-bench-tool-nightly/README.md).

See the [source notice](../TOOLS.md#source-and-licenses).

- [dsv41-c320-load-shapes](../../handoffs/deepseek-v4-1-flash/dsv41-c320-load-shapes/README.md). Independent shape and routing evidence across load points.

- Supporting serving handoffs. [model-intake](../../handoffs/glm-5-2/model-intake/README.md), [decode-step-anatomy](../../handoffs/glm-5-2/decode-step-anatomy/README.md), [sim-acceptance-waiver](../../handoffs/glm-5-2/sim-acceptance-waiver/README.md), [measurement-discipline](../../handoffs/glm-5-2/measurement-discipline/README.md), [decode-kv-capacity](../../handoffs/glm-5-2/decode-kv-capacity/README.md), [decode-max-running-graph-bs](../../handoffs/glm-5-2/decode-max-running-graph-bs/README.md), [shell-harness-traps](../../handoffs/glm-5-2/shell-harness-traps/README.md), [jit-cache-warmup](../../handoffs/glm-5-2/jit-cache-warmup/README.md), [node-preflight](../../handoffs/glm-5-2/node-preflight/README.md).

## Similar tasks

- [kernel profiling](../kernel_profiling/README.md). Use profiling first if the hot operation or issued distribution is still unknown.

## Related tasks

- [calibprof server profile](../calibprof_server_profile/README.md). Capture the served shape and native MTP phases.
- [operator workset extraction](../operator_workset_extraction/README.md). Use calibrated bench outputs to select and verify workset cases.

## References

Original Infera Knowledge draft task `decode_bench_tool_build`. [Parent brief](assets/main.task/readme.md) · [Leaf contract](assets/build_tool.task/readme.md).

[Forge readiness and the three tool boundaries](../../utils/forge-readiness.md) and [served profiling](../../utils/profiling.md).

[DeepSeek-V4.1 Flash C320 decode workflow](../../workflows/dsv41-c320-decode-kernels/README.md).
