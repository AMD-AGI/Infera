# Attribute live and replayed kernel profiles

**Tags** `scope:di` `scope:aggregated` `goal:max-tput` `kind:task` `stage:d` `stage:p` `bottleneck:kernel` `method:profiling` `agent_sys_type:task` `main_propose:analysis` `role:diagnostic`

## Purpose

Profile at the measured operating point. Join graph-on timings to same-shape eagerly recorded rows. Keep rank visibility, phase identity, profile perturbation, and the ISL and occupancy sweep axes.

## Inputs and prerequisites

Pinned model, image, engine and measured load point; shape/rank roles and MTP phases; a profiler-off baseline and the matching profiler/on or eager attribution arm. Use the same effective dispatch, request mix and graph definition where each measure permits.

## Procedure

From the Infera checkout root, export the task into your
[workspace](../../README.md#export-and-inspect-native-packages),
then inspect the exported package with ASTK.

```sh
astk="$PWD/agent_sys/tools/skill/lib/astk.py"
wiki="$PWD/agent_sys/inference_wiki"
package=$(python3 "$wiki/utils/export_package.py" kernel_profiling "${WIKI_WORKSPACE:?set a dedicated workspace outside agent_sys}/kernel_profiling")
python3 "$astk" inspect "${package:?export the task first}" --var infera_repo="$PWD" --var model_dir="$MODEL_DIR" --var image="$IMAGE"
python3 "$astk" show "${package:?export the task first}" --var infera_repo="$PWD" --var model_dir="$MODEL_DIR" --var image="$IMAGE"
```

Use the [task runner skill](../../../tools/skill/agent-sys-task-runner/SKILL.md)
to prepare and execute the AI leaf. Supply the matching workload, accelerator
allocation and pinned image. Some historical command items refer to pinned
source revisions or fixtures whose public availability varies. Use their
recorded dependencies and limits when deciding whether to reproduce or
port the method.

### Timeline attribution at the actual operating point

1. Select a live steady workload interval from the benchmark's actual
   phase transitions, request distribution and server log. Record graph
   bucket, stage, rank, running request count and MTP execution rows.
   Check that the profile did not start during cache warmup or a small-batch
   ramp, and that export/stop time is outside the measured model step.
2. Recover step boundaries using the pinned runtime's graph or forward
   markers and matching step logs. Verify complete steps, expected operator
   inventory and timing against a profiler-off neighboring window. Record
   missing launches, graph-packet capture and timing perturbations. A logical
   torch stream can correspond to a HIP hardware queue whose assignment may
   change across decode, prefill or profiling.
3. Prepare a trace-analysis config with `scope`, `timestamp_unit`, one
   `device_pids` value, actual `device_categories`, `stream_field`, verified
   `main_streams`, ordered kernel-name regex `rules` (category, pattern,
   communication boolean), and explicit `windows` (ID, start, end).
   Run the portable interval analyzer on a Chrome trace JSON or gzip export.
   Integer `ts` and `dur` values stay exact. Floating-point values carry
   float64 precision, so give absolute epoch-nanosecond times as integers or
   relative to the capture. Coverage counts zero-duration events inside a
   window apart from events outside every window.

   ```bash
   python3 -I "$wiki/utils/profile_spans.py" "$TRACE_FILE" \
       --config "$RUN_DIR/profile-window.json" --json "$RUN_DIR/profile-observations.json"
   ```

   Retain summed durations, per-category unions, device union-idle,
   communication-only elapsed time, unknown streams and exclusive attribution.
   Check that exclusive time and idle close to the declared window. The
   main-stream attribution and exposed-only spans are measurements of the
   selected trace, with dependency and overlap interpretation recorded
   separately. Verify the actual hardware queue/stream topology if the
   experiment is intended to change communication overlap.
4. Extract the measured operation worksets, including live shapes, bytes,
   precision, padded token rows and dispatch. Measure applicable compute or
   link bandwidth using the actual shapes or message sizes. Preserve the
   observed wall time and bandwidth floor, so that the Workflow can estimate
   the feasible improvement and select an appropriately scoped follow-up.

## Outputs and validation

The native leaf produces kernel profile and decode sweep (`kernel_profile / decode_bench_sweep`). The original validator and its graph permissions govern what is accepted. A seal verifies that output contract. Live GPU or serving claims require the checks and measured comparisons defined in the leaf. Preserve a
[diagnostic observation report](../diagnostic-observations.md) alongside
the native output, including actual profiled rank/phase, graph identity,
load/context and padding, wall-time and kernel-span coverage. Distinguish
total kernel time from exposed elapsed spans and unattributed time.
Use matched-control and graph-on/graph-off scope for causal claims.

## Examples and handoffs

- [DeepSeek-V4.1-Flash C320 load and workset shapes](../../handoffs/deepseek-v4-1-flash/dsv41-c320-load-shapes/README.md)
- [Per-run analysis toolkit (llsum, bneck, qseries, isl_series, jsonl_score, argdiff, extract_pd_stats)](../../handoffs/glm-5-2/analysis-toolkit/README.md)
- [Locate the binding PD stage (queue states, Little's law)](../../handoffs/glm-5-2/bottleneck-localization/README.md)
- [Decode step anatomy and operator cost model](../../handoffs/glm-5-2/decode-step-anatomy/README.md)
- [Kernel profiling overview: where to profile (bench vs live), graph-mode attribution via an eager twin, per-phase split, communication share, and what each ROCm profiler can see — decision guide and index](../../handoffs/glm-5-2/kernel-profiling-overview/README.md). [Package evidence](assets/examples/kernel-profiling-overview/README.md)
- [Kernels and kernel configs](../../handoffs/glm-5-2/kernels/README.md)
- [Measurement discipline: is a delta real?](../../handoffs/glm-5-2/measurement-discipline/README.md)
- [Miscellaneous diagnostics and instrumentation](../../handoffs/glm-5-2/misc/README.md)
- [Decode-side "prefill" shapes: operator shapes and hot-op ranking of TARGET_VERIFY / DRAFT_EXTEND_V2 on the PD decode leg (GLM-5.2)](../../handoffs/glm-5-2/profile-decode-side-prefill-shapes/README.md). [Package evidence](assets/examples/profile-decode-side-prefill-shapes/README.md)
- [E2E profiling on the live PD server: torch/kineto windows, stack sampling, node probes, boundary shims, fault tools, and the verify-graph visibility problem](../../handoffs/glm-5-2/profile-e2e-live-server/README.md). [Package evidence](assets/examples/profile-e2e-live-server/README.md)
- [Kernel profile: GLM-5.2 decode, TP8 / EP8 / DP-attention, C=256, ISL 70k / OSL 10k (in-process bench)](../../handoffs/glm-5-2/profile-ep8-c256-decode/README.md). [Package evidence](assets/examples/profile-ep8-c256-decode/README.md)
- [Kernel profile: TP8 / EP1 / DP-attention / C=256 decode with three candidate kernel PRs (#51, #50, #54) — backend gate, ceiling, deltas](../../handoffs/glm-5-2/profile-pr51-50-54-c256/README.md). [Package evidence](assets/examples/profile-pr51-50-54-c256/README.md)
- [Heterogeneous-ISL batches in the in-process decode bench: feature, F1-F4 findings, verification runs (GLM-5.2)](../../handoffs/glm-5-2/sweep-heterogeneous-isl-batch/README.md). [Package evidence](assets/examples/sweep-heterogeneous-isl-batch/README.md)
- [300K-ISL fraction sweep at C=64 with the in-process decode bench (GLM-5.2, TP8 / EP1 / DP-attention)](../../handoffs/glm-5-2/sweep-isl-300k-fraction-c64/README.md). [Package evidence](assets/examples/sweep-isl-300k-fraction-c64/README.md)
- [500K-ISL fraction sweep at C=48 (TP8 / EP1 / DP-attention) with the in-process decode bench](../../handoffs/glm-5-2/sweep-isl-500k-fraction-c48/README.md). [Package evidence](assets/examples/sweep-isl-500k-fraction-c48/README.md)
- [TP4 / EP4 decode sweep, DP attention off vs on, C = 4..24 (in-process decode bench, GLM-5.2)](../../handoffs/glm-5-2/sweep-tp4-ep4-dpa/README.md). [Package evidence](assets/examples/sweep-tp4-ep4-dpa/README.md)
- [TP4 / DP-attention high-concurrency decode sweep: EP off (ep1) vs EP on (ep4), C = 64 / 96 / 128 (+ C >= 160 infeasibility)](../../handoffs/glm-5-2/sweep-tp4-highconc-ep/README.md). [Package evidence](assets/examples/sweep-tp4-highconc-ep/README.md)
- [TP4 / EP1 (no expert parallel) / DP-attention decode sweep, C=4..48, with a same-node EP4 control (GLM-5.2, in-process bench)](../../handoffs/glm-5-2/sweep-tp4-noep-dpa/README.md). [Package evidence](assets/examples/sweep-tp4-noep-dpa/README.md)
- [TP8 DP-attention decode sweep: EP8 vs EP1 at C=48..320, and its link to the C=256 kernel profiles](../../handoffs/glm-5-2/sweep-tp8-ep8-vs-ep1/README.md). [Package evidence](assets/examples/sweep-tp8-ep8-vs-ep1/README.md)
- [Tool 3: in-process whole-step decode bench (TpModelWorker + EAGLEWorkerV2, synthetic KV, simulated acceptance)](../../handoffs/glm-5-2/tool-inprocess-step-bench/README.md)
- [Muse TP4 C40 calibrated live VERIFY profiling window](../../handoffs/muse-spark-open/muse-calibprof-tp4-c40-v180p1/README.md)
- [Muse static EP4 expert permutation reduces measured peer wait](../../handoffs/muse-spark-open/muse-ep4-expert-placement/README.md)
- [Muse TP4/EP4 C40 decode step diagnostic](../../handoffs/muse-spark-open/muse-tp4-decode-step-anatomy/README.md)
- [Muse TP8 SDMA setting removes observed VERIFY slow mode](../../handoffs/muse-spark-open/pdx-muse-tp8-sdma-baseline/README.md)
- [DeepSeek-V4.1 SGLang vLLM-aligned MoE engagement check](../../handoffs/deepseek-v4-1-flash/dsv41-sglang-vllm-aligned-moe-engagement/README.md)

- [Kimi-K3 kernel/page-first host-cache restore measurement](../../handoffs/kimi-k3/kimi-k3-hicache-kernel-restore/README.md)

### Original expert experiment examples

- [DeepSeek-V4.1 Flash HIP stream-to-hardware-queue mapping probe](../../handoffs/deepseek-v4-1-flash/dsv41-hip-hardware-queue-probe/README.md)
- [DeepSeek-V4.1 Flash vLLM prefill critical path and exposed communication](../../handoffs/deepseek-v4-1-flash/dsv41-prefill-critical-path-k92/README.md)
- [DeepSeek-V4.1 Flash RCCL pair bandwidth at the prefill message shape](../../handoffs/deepseek-v4-1-flash/dsv41-rccl-message-shape-microbench/README.md)
- [GLM-5.2 SGLang-main GPU active spans and exclusive communication from traces](../../handoffs/glm-5-2/glm-sglmain-actual-gpu-span-analysis/README.md)
- [GLM-5.2 SGLang HiCache write-back quota and backup copy cost](../../handoffs/glm-5-2/glm52-hicache-writeback-quota/README.md)
- [GLM-5.2 SGLang fused indexer row grouping for K3 verify shapes](../../handoffs/glm-5-2/glm52-indexer-k3-dispatch-grouping/README.md)
- [GLM-5.2 SGLang decode kernel visibility and roofline cost review](../../handoffs/glm-5-2/glm52-kernel-cost-roofline-review/README.md)
- [GLM-5.2 SGLang prefill PP idle time and write-back synchronization](../../handoffs/glm-5-2/glm52-prefill-writeback-fence-diagnosis/README.md)

### Qwen3.8-Flash-Next on MI455X

- [Qwen3.8-Flash-Next SGLang hyper-connection mix threshold 256 for decode rows on MI455X](../../handoffs/qwen-3-8-flash-next/qwen38-hc-mix-threshold/README.md)
- [Qwen3.8-Flash-Next SGLang shortest-prefill-first ranking with an in-place prompt match and ranking-match reuse on MI455X](../../handoffs/qwen-3-8-flash-next/qwen38-spf-rank-reuse/README.md)
- [Qwen3.8-Flash-Next SGLang and aiter fork round-3 kernels adopted on one MI455X (AgentX FAST)](../../handoffs/qwen-3-8-flash-next/qwen38-fork-stack-adoption/README.md)

## Similar tasks

- [calibprof server profile](../calibprof_server_profile/README.md). Use calibrated capture when graph replay requires attribution to the capture callsite.

## Related tasks

- [decode bench tool build](../decode_bench_tool_build/README.md). Reproduce a real phase for cheaper sweeps.
- [operator workset extraction](../operator_workset_extraction/README.md). Extract timed operators at the live distribution.

## References

Original Infera Knowledge draft task `kernel_profiling`. [Parent brief](assets/main.task/readme.md) · [Leaf contract](assets/kernel_profiling.task/readme.md).

[Profiling methods](../../utils/profiling.md) and [Little's law diagnosis](../queue-residence/README.md).

[End-to-end decode kernel optimization](../../workflows/decode-kernel-optimization/README.md).
