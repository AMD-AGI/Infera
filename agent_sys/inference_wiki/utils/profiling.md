# Profile the live path and shorten the inner loop

Implementation reference for the [kernel profiling Task](../tasks/kernel_profiling/README.md), [calibrated profiling Task](../tasks/calibprof_server_profile/README.md), and [decode-bench tool build Task](../tasks/decode_bench_tool_build/README.md).

Use the smallest experiment that preserves the suspected path. Return to the unchanged serving measurement contract in the [serving optimization workflow](../workflows/serving-optimization/procedure.md) before crediting a speedup.

| Experiment | Preserved boundary | Use its result for |
| --- | --- | --- |
| Isolated operator | A declared tensor case, backend and hardware | Correctness and time of one call under that case |
| In-process worker | The engine's real forward path for a fixed batch and chosen KV state | Matched step costs, graph dispatch, and operator attribution |
| Fake-input serving or a fake-KV decode leg | Whichever scheduler, admission, batching, API and decode paths the harness actually runs | Local occupancy and step trends. Record which prefill or KV transfer paths the harness runs and whether the output is meaningful. |
| Profiled DI serving | Real workload with instrumentation over a bounded window | Stage attribution and hypotheses |
| Profiler-off DI serving | Real workload, native scheduling, transport, caches and output | Goodput-qualified throughput and tail latency |

Generated prompts sent through the real paired engine exercise more of the system than prefilled synthetic KV. Inspect fake/in-process inputs for valid lengths, slot/page tables, finite dtypes, layout, sequence and expert routing, and representative rank-local distributions. Record every substitution. For speculative decode time the draft, verify and extend phases on the actual configured graph path and record how acceptance was produced. Synthetic KV and forced acceptance are useful timing probes with an explicit boundary. Use real prompts, native acceptance and output checks when the result is intended to represent a serving configuration.

## Capture on a running service

Follow the [stock and calibrated live-capture task](../tasks/calibprof_server_profile/README.md)
for both operator-visible stock profiling and the exact Jiejing fork kit.
The task distinguishes a steady window on a prepared worker, capture-time
graph attribution and attaching to an existing process.

1. Reproduce the profiler-off operating point. Pin engine, runtime, model metadata, image digest, GPU assignment and workload. Pick the role, target ranks and interval once the service has warmed up. Keep the profiler control endpoint on an authorized path and select an output directory writable in the worker container, backed by the task's artifact mount.
2. Start the capture with the pinned engine's documented API or markers. In current SGLang docs the worker's `/start_profile` and `/stop_profile` are admin endpoints. Use role-specific captures for Torch profiler in DI and preserve the configured admin authentication. For vLLM, enable its documented profiler configuration and pair each start with a stop. The [public profiling example](../../examples/02b_profiling_qwen36/README.md) shows a fixed-load profiler-off/diagnostic pair and the version-specific Infera route. [SGLang profiler endpoints](https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling) · [vLLM profiling](https://docs.vllm.ai/en/stable/contributing/profiling/)
3. Capture just enough repeated steps to answer the question. Retain a graph-replay view for production timing where supported and a matched eager trace for source attribution when graph payloads are opaque. Record actual replay counters and observed kernel dispatch. For cold graph construction, allow around 30 minutes when the task budget supports it. Use health, build-directory timestamps, compiler progress and logs to diagnose an apparent stall before restarting.
4. Drain and finalize. Verify the expected worker roles and ranks, closed files, nonempty kernel events, matching graph mode, step counts, missing symbols, overhead and attributable timeline. Report partial rank coverage or incompatible clock domains as such. Use profiler-off throughput in the serving score. [Torch profiler](https://docs.pytorch.org/docs/stable/profiler.html) · [ROCm selected-region tracing](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html) · [NVIDIA Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/)

## Qualify a calibrated or patched profiler

The public ROCprofiler-SDK work associated with Jiejing Zhang improves how a replayed dispatch maps back to its graph capture call. Track the reviewed change and its dependencies against your installed SDK revision. ROCm's selected-region capture is the portable entry point. [Graph attribution proposal](https://github.com/ROCm/rocm-systems/pull/14887) · [Capture correlation proposal](https://github.com/ROCm/rocm-systems/pull/14211) · [SGLang ROCm profiling workflow](https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling#using-rocprofv3-selected-regions-with-start-profile-on-amd-rocm)

1. Build any approved patched SDK in the serving container image's matching ROCm environment. Stage the exact tool and SDK libraries inside the profiling container. Record source revision, image digest, compiler, build hashes and the library actually loaded by each profiled worker. Runtime wheels and loader paths can change the resolved library.
2. Before loading model weights, run a small eager and graph-replay probe with a few known named kernels. Require the expected order and counts, identified kernel symbols, a closed trace, and marker and timestamp alignment. Where the variant provides strict intervals or dropped-record counters, keep those outcomes. Compare at least one observed span with an independent device timer. Unexplained clock or correlation gaps limit attribution.
3. Run the instrumented serving worker with collection paused during startup. For the stock selected-region workflow, launch the existing worker command beneath `rocprofv3 --selected-regions --kernel-trace -d "$TRACE_DIR" --`. Under the steady workload, call SGLang's authenticated `/start_profile` with a bounded `num_steps` and `activities: ["ROCPROF"]`, on the chosen role, then finalize. Validate trace output in the mounted directory and one closed, attributable window per expected rank. For capture-site attribution, explicitly capture graph construction as a separate diagnostic arm and validate that the replayed records carry capture IDs. Score the same workload in the profiler-off arm. [ROCm profiling analysis](https://rocm.blogs.amd.com/software-tools-optimization/kernel-analysis-deep/README.html)

Export a table with role, rank, phase, effective shape and dtype, call count, median and tail duration, total device time, critical-span overlap, backend, graph status, trace identity, symbol confidence and uncovered share. Ship the public table or a synthetic fixture with the [handoff packup skill](../../tools/skill/agent-sys-handoff-packup/SKILL.md). Capture metadata and raw traces can carry model, workload or machine identifiers. Inspect them before any public handoff.

## Reuse the original task and calibration evidence

The [decode benchmark](../tasks/decode_bench_tool_build/README.md)
and [profiling tasks](../tasks/kernel_profiling/README.md)
provide the original leaf instructions and the accepted fake-input,
in-process, and served capture artifacts. Follow those inputs from request
and model state through graph-on/eager alignment. Check live measured
case frequency against the replay shape grid and keep a CPU-verifiable
result alongside the collected traces.

The [calibrated live profiling task](../tasks/calibprof_server_profile/README.md)
carries the actual kit, a selftest and strong event-accounting validators.
The [C320 DeepSeek-V4.1 handoff](../tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/README.md)
retains four-rank capture summaries, timing rollups and reproduction checks.
Its source table can be regenerated on CPU. The raw GPU capture and its
runtime are distinct prerequisites. The
[C320 load and workset shapes Handoff](../handoffs/deepseek-v4-1-flash/dsv41-c320-load-shapes/README.md)
preserves separately derived occupancy and context measurements. The
[Decode kernel optimization workflow's analysis and decisions](../workflows/decode-kernel-optimization/README.md#analysis-and-decisions)
describe why shape coverage needs its own gate alongside timing and
graph attribution.
