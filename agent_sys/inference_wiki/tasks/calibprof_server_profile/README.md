# Capture calibrated served GPU profiles

**Tags** `scope:di` `scope:aggregated` `goal:max-tput` `kind:task` `stage:d` `stage:p` `bottleneck:kernel` `method:calibrated-profiling` `agent_sys_type:task` `main_propose:analysis` `role:diagnostic`

## Purpose

Build a pinned SDK, prove graph replay in a bounded smoke window, capture each serving rank, and recompute causality and attribution. The recorded capture is a diagnostic arm.

## Inputs and prerequisites

An authorized live server and load harness, an allocation ID and the pinned SDK, engine image and operating point. Record device/rank placement, graph mode, reference timing and symbol coverage before choosing capture mode.

## Procedure

The [live profiling procedure](assets/calibprof_profile.task/kit/live-profiling.md)
uses the same serving point for the stock ROCm workflow and a teammate's calibrated
fork. Select a method by the attribution the question requires.

| Method | Procedure | Evidence boundary |
| --- | --- | --- |
| Stock or naive | Start the existing worker with stock `rocprofv3 --selected-regions`, then request a short live capture. SGLang's Torch profiler is a second stock route. | Kernel and phase visibility depend on the loaded image and graph path. The task also ships a stock SDK smoke, which exercises the binary on a small workload. |
| Calibrated fork, live window | Build the pinned SDK and inject the checked hook before worker start. Trigger only when the serving ranks have reached the agreed load. | The DeepSeek-V4.1 C320 handoff preserves the original four-rank decode attribution and CPU replay. The serving launcher and raw GPU traces are external. |
| Calibrated fork, graph capture and replay | Run a separate arm with the same hook in `capture` mode and verify capture IDs on replay. | The task carries the capture-mode probe and attributes a replay to its graph construction site only when the trace contains the matching IDs. |

For already-started processes, the procedure also explains when stock
`rocprofv3 --attach` is usable and how to recognize an empty attachment.

From the Infera checkout root, export the task into your
[workspace](../../README.md#export-and-inspect-native-packages),
then inspect the exported package with ASTK.

```sh
astk="$PWD/agent_sys/tools/skill/lib/astk.py"
wiki="$PWD/agent_sys/inference_wiki"
package=$(python3 "$wiki/utils/export_package.py" calibprof_server_profile "${WIKI_WORKSPACE:?set a dedicated workspace outside agent_sys}/calibprof_server_profile")
python3 "$astk" inspect "${package:?export the task first}" --var infera_repo="$PWD" --var allocation_id="$ALLOCATION_ID" --var muse_harness="$PROFILE_HARNESS"
python3 "$astk" show "${package:?export the task first}" --var infera_repo="$PWD" --var allocation_id="$ALLOCATION_ID" --var muse_harness="$PROFILE_HARNESS"
```

Use the [task runner skill](../../../tools/skill/agent-sys-task-runner/SKILL.md)
to prepare and execute the AI leaf. Supply the matching workload, accelerator
allocation and pinned image. Some historical command items refer to pinned
source revisions or fixtures whose public availability varies. Use their
recorded dependencies and limits when deciding whether to reproduce or
port the method.

## Outputs and validation

The native leaf produces calibrated profiler evidence (`calibprof_server_profile`). The original validator and its graph permissions govern what is accepted. A seal verifies that output contract. Live GPU or serving claims require the checks and measured comparisons defined in the leaf. Preserve a
[diagnostic observation report](../diagnostic-observations.md) alongside
the native output, identifying selected rank-local load windows, graph
replay identity, attributed/unattributed spans and all missing roles/bins.
Record instrumentation mode and separate profiler-off timing.

With `astk` and `package` set as above, check the retained C320 handoff
with the native completeness and evidence validators. Set `TMPDIR` to
task-owned artifact storage for validator work and test fixtures.

```sh
TMPDIR="${WIKI_WORKSPACE:?set a dedicated workspace}" python3 "$astk" check --package "$package" --kind calibprof_server_profile \
  --content "$package/assets/examples/dsv41-calibprof-c320-decode" --allow-unset-vars
```

## Examples and handoffs

- [DeepSeek-V4.1-Flash SGLang PD AgentX C320 baseline](../../handoffs/deepseek-v4-1-flash/dsv41-c320-baseline/README.md)
- [DeepSeek-V4.1 Flash C320 calibrated served GPU profile](../../handoffs/deepseek-v4-1-flash/dsv41-calibprof-c320-decode/README.md). [Package evidence](assets/examples/dsv41-calibprof-c320-decode/README.md)
- [Muse TP4 C40 calibrated live VERIFY profiling window](../../handoffs/muse-spark-open/muse-calibprof-tp4-c40-v180p1/README.md)
- [Muse TP4 C40 calibrated capture-to-replay attribution](../../handoffs/muse-spark-open/muse-calibprof-tp4-c40-v180p3-capture/README.md)

## Similar tasks

- [kernel profiling](../kernel_profiling/README.md). Kernel profiling covers phase, shape and timing attribution without requiring the calibrated fork.

## Related tasks

- [operator workset extraction](../operator_workset_extraction/README.md). Convert an attributed operator distribution into real-input cases.
- [agentx experiment review](../agentx_experiment_review/README.md). Keep the instrumented result separate from the scored run.

## References

Original Infera Knowledge draft task `calibprof_server_profile`. [Parent brief](assets/main.task/readme.md) · [Leaf contract](assets/calibprof_profile.task/readme.md).

[Profiling methods](../../utils/profiling.md) and [Forge prerequisites](../../utils/forge-readiness.md).

[End-to-end decode kernel optimization](../../workflows/decode-kernel-optimization/README.md).
