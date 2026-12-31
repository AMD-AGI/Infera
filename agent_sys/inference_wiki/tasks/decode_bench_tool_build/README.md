# Build and calibrate decode bench tools

**Tags** `scope:di` `goal:max-tput` `kind:task` `stage:d` `bottleneck:kernel` `method:decode-bench` `agent_sys_type:task` `main_propose:inprocess`

## Purpose

Keep the original comparison between fake-input, per-operator and in-process step measurements. Preserve scheduler behavior, local shapes, measured phase mix and the real-server equivalence gate.

## Inputs and prerequisites

Pinned model, image, engine source and live deployment context, plus the target phase and hypothesis. Obtain rank-local shapes and graph, MTP, KV, routing and occupancy details from a live observation. Confirm the chosen tool boundary contains the operation before porting it.

## Procedure

From the Infera checkout root, export the task into your
[workspace](../../README.md#export-and-inspect-native-packages),
then inspect the exported package with ASTK.

```sh
astk="$PWD/agent_sys/tools/skill/lib/astk.py"
wiki="$PWD/agent_sys/inference_wiki"
package=$(python3 "$wiki/utils/export_package.py" decode_bench_tool_build "${WIKI_WORKSPACE:?set a dedicated workspace outside agent_sys}/decode_bench_tool_build")
python3 "$astk" inspect "${package:?export the task first}" --var infera_repo="$PWD" --var model_dir="$MODEL_DIR" --var image="$IMAGE"
python3 "$astk" show "${package:?export the task first}" --var infera_repo="$PWD" --var model_dir="$MODEL_DIR" --var image="$IMAGE"
```

Use the [task runner skill](../../../tools/skill/agent-sys-task-runner/SKILL.md)
to prepare and execute the AI leaf. Supply the matching workload, accelerator
allocation and pinned image. Some historical command items refer to pinned
source revisions or fixtures whose public availability varies. Use their
recorded dependencies and limits when deciding whether to reproduce or
port the method.

## Outputs and validation

The native leaf produces decode bench tool (`decode_bench_tool`). The original validator and its graph permissions govern what is accepted. A seal verifies that output contract. Live GPU or serving claims require the checks and measured comparisons defined in the leaf.

## Examples and handoffs

- [DeepSeek-V4.1-Flash C320 load and workset shapes](../../handoffs/deepseek-v4-1-flash/dsv41-c320-load-shapes/README.md)
- [DeepSeek-V4.1 Flash full speculative decode benchmark tools](../../handoffs/deepseek-v4-1-flash/dsv41-decode-bench-tool-nightly/README.md). [Package evidence](assets/examples/dsv41-decode-bench-tool-nightly/README.md)
- [DeepSeek-V4.1 Flash fake-input native decode](../../handoffs/deepseek-v4-1-flash/dsv41-fake-input-decode/README.md). [Package evidence](assets/examples/dsv41-fake-input-decode/README.md)
- [DeepSeek-V4.1 Flash vLLM speculative in-process benchmark](../../handoffs/deepseek-v4-1-flash/dsv41-inproc-tools-vllm/README.md). [Package evidence](assets/examples/dsv41-inproc-tools-vllm/README.md)
- [Decode bench / profiling tools: which of the three tool families answers which question (overview)](../../handoffs/glm-5-2/decode-bench-tools-overview/README.md). [Package evidence](assets/examples/decode-bench-tools-overview/README.md)
- [Decode step anatomy and operator cost model](../../handoffs/glm-5-2/decode-step-anatomy/README.md)
- [JIT caches, graph capture time and warm-up hangs](../../handoffs/glm-5-2/jit-cache-warmup/README.md)
- [Measurement discipline: is a delta real?](../../handoffs/glm-5-2/measurement-discipline/README.md)
- [Model intake: characterize a new model before tuning (dtype inventory, KV cell, compute budget, feature switches, silent defaults)](../../handoffs/glm-5-2/model-intake/README.md)
- [Node preflight and health](../../handoffs/glm-5-2/node-preflight/README.md)
- [Shell and harness traps](../../handoffs/glm-5-2/shell-harness-traps/README.md)
- [Simulated acceptance waives correctness](../../handoffs/glm-5-2/sim-acceptance-waiver/README.md)
- [Tool 1: fake-input decode through the real SGLang server (fake KV transfer backend + `--fake-prefill` client)](../../handoffs/glm-5-2/tool-fake-input-decode/README.md). [Package evidence](assets/examples/tool-fake-input-decode/README.md)
- [Tool 3: in-process whole-step decode bench (TpModelWorker + EAGLEWorkerV2, synthetic KV, simulated acceptance)](../../handoffs/glm-5-2/tool-inprocess-step-bench/README.md). [Package evidence](assets/examples/tool-inprocess-step-bench/README.md)
- [Tool 2: per-operator decode/prefill micro-bench inside SGLang (a teammate's, AKLR repo) — second-hand, code-read only](../../handoffs/glm-5-2/tool-perop-microbench/README.md). [Package evidence](assets/examples/tool-perop-microbench/README.md)

- [GLM-5.2 long-context standalone fake decode benchmark](../../handoffs/glm-5-2/fake-decode-long-c16-reproduction/README.md)

## Similar tasks

- [kernel profiling](../kernel_profiling/README.md). Use profiling first if the hot operation or issued distribution is still unknown.

## Related tasks

- [calibprof server profile](../calibprof_server_profile/README.md). Capture the served shape and native MTP phases.
- [operator workset extraction](../operator_workset_extraction/README.md). Use calibrated bench outputs to select and verify workset cases.

## References

Original Infera Knowledge draft task `decode_bench_tool_build`. [Parent brief](assets/main.task/readme.md) · [Leaf contract](assets/build_tool.task/readme.md).

[Forge readiness and the three tool boundaries](../../utils/forge-readiness.md) and [served profiling](../../utils/profiling.md).

[End-to-end decode kernel optimization](../../workflows/decode-kernel-optimization/README.md).
