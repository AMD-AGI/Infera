# Compare stock profiling and the calibrated live window

**Tags** `scope:di` `goal:max-tput` `kind:tool` `stage:p` `stage:d` `engine:sglang` `bottleneck:kernel` `method:profiling` `method:calibrated-profiling`

This procedure belongs to the calibrated profiling task. Record the pinned
serving recipe, image digest, device and rank layout, workload, offered
load, observed occupancy and graph mode. Use a fresh artifact directory
mapped to the same path inside the worker. Run each profiler in its own
diagnostic trial. Compare serving performance using the same workload with
profiling disabled.

## Stock or naive capture

If graph attribution is unnecessary, start with the profiler already in
the serving image. Wrap the normal worker launch in a Bash launcher,
using its existing arguments as `serve_args`. Check the installed
`rocprofv3 --help` for selected-region support first.

```bash
rocprofv3 --selected-regions --kernel-trace --output-format csv \
  -d "${PROFILE_TRACE_DIR:?set the mounted trace directory}" -- \
  python3 -m sglang.launch_server "${serve_args[@]}"
```

At steady load, trigger a short window on the selected worker's admin
endpoint, with its configured authentication. Use the same request with
`["CPU","GPU"]` for the standard SGLang Torch profiler in a separate run
started without the rocprofv3 wrapper.

```bash
{
  printf '%s\n' 'Content-Type: application/json'
  if [ -n "${SGLANG_ADMIN_API_KEY:-}" ]; then
    printf 'Authorization: Bearer %s\n' "$SGLANG_ADMIN_API_KEY"
  fi
} | curl --fail-with-body --silent --show-error --header @- \
    --data '{"num_steps":20,"activities":["ROCPROF"]}' \
    "${PROFILE_WORKER_API:?set the worker admin URL}/start_profile"
```

Set `SGLANG_TORCH_PROFILER_DIR` on the worker to the artifact mount before
launch when using Torch. Wait for the requested steps to complete and
drain and gracefully finish the stock rocprofv3 run so its output is
written. Check the captured ranks and compare kernel records against the
expected launches. A successful API response alone establishes that the
window was requested. The historical Torch handoff includes its
`dtrace_graph_launch.py` graph-visibility check and recorded zero
target-verify records on some graph paths.
[SGLang profiling API and ROCm selected regions](https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling#using-rocprofv3-selected-regions-with-start-profile-on-amd-rocm)
· [Recorded live Torch procedure](../../../../kernel_profiling/assets/examples/profile-e2e-live-server/README.md#live-torchkineto-window-procedure)

For a worker that is already running and was started with attachment
enabled, stock `rocprofv3 --attach` can collect future events. Check the
binary supports the flags and the allocated container has authorized
trace access to the target. Use each target rank's actual PID and a
bounded collection duration. Where supported, explicitly request
synchronous output if the next step reads the files immediately.
Attaching after graph construction misses those past capture events.
An archived GLM-5.2 attachment on ROCprofiler-SDK 1.1.0 returned success
with no files. Treat an empty capture as a failed collection.
[ROCm process attachment and output behavior](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3-process-attachment.html)
· [Recorded attachment and graph visibility](../../../../kernel_profiling/assets/examples/profile-e2e-live-server/README.md#graph-visibility-choose-the-path)

## Live capture with the calibrated fork

Before the build or a topology change, check the exact worker configuration
with `python3 -I analysis/calib_topology.py "$SERVER_CONFIG"` from the kit
directory. The portable collector supports PP=1 and independent DP replicas.
An attention-DP axis declared separately as `attn-dp-size` shares the
physical TP group, as in C320 (TP4, physical DP1, attention DP4). Upstream
`enable-dp-attention` with a DP size greater than one and PP > 1 require
topology identity that the sidecars do not carry. The preflight and the
evidence gate reject those layouts before making a worker-coverage claim.

1. Copy the [calibrated kit](README.md) into task-owned storage. Build
   the SDK with its JSON tool in the pinned serving container. The
   historical run used `diag/rocm72-capture-node-map-v35` pinned to
   `ae7c95f4aa81330c1c5e05a5ee3ebc7977d8496b`. Verify the staged source
   commit and the build digests before launch. The fork improves
   capture-site attribution and can audit raw GPU timestamps. Kernel time
   should retain the original GPU time units.
   [Recorded fork revision](https://github.com/jiejingzhangamd/rocm-systems/commit/ae7c95f4aa81330c1c5e05a5ee3ebc7977d8496b)
2. Run [the one-GPU smoke](node/in_container_smoke.sh) in the same image.
   The task requires the window verdict to pass. The additional capture
   probe, native HIP probes and stock rocprofv3 timing are diagnostic. The
   stock probe exercises a small eager workload. It supplies no matched
   graph-replay or serving comparison.
3. Launch the target worker with the kit's [Python hook](hook/sitecustomize.py)
   on its worker Python path and the built SDK and JSON tool injected. Set
   these variables in the actual worker environment before Python starts.
   Use a fresh trace directory in the worker's artifact mount. The SDK
   build directory must contain `lib/rocprofiler-sdk/librocprofiler-sdk-json-tool.so`.

   ```sh
   : "${CALIB_SDK_BUILD:?set the mounted SDK build directory}"
   : "${CALIB_TRACE_DIR:?set the fresh mounted trace directory}"
   export CALIB_SDK_BUILD CALIB_TRACE_DIR
   export CALIB_ENABLE=1 CALIB_MODE=window CALIB_STEPS=20
   ```

   An unset `CALIB_ENABLE` leaves the hook idle. Before starting measured
   load, confirm every expected scheduler PID has a `calib-<pid>.log`
   with `init mode=window`, the intended fork libraries in `sdk_maps` and
   `patched ModelRunner.forward`. Check the worker stderr for setup
   failures and stop the profiling arm if any expected acknowledgement
   is missing. Copy the exact serving configuration for the validators.
   The window path leaves graph construction untraced.

   The retained DeepSeek-V4.1 C320 image dropped the inherited Python
   path and calibration variables when launching its schedulers. Its
   recorded fix used a D-only `.pth` boot hook in site-packages before
   Torch import and the fork SDK at the ROCm wheel's resolved library
   paths. Verify the active worker environment and libraries before
   choosing the image-specific injection.
   [Capture environment and paths](README.md) · [DeepSeek boot-hook and SDK configuration](../../examples/dsv41-calibprof-c320-decode/items/env/environment.md#calibrated-profiler-fork)
4. Maintain the selected load until every rank finishes the requested
   number of forwards. From the launcher on the matching mount, create
   `start_window` under `CALIB_TRACE_DIR` once the observed occupancy is
   stable. Workers enter their windows on their next forward. Check the
   closed windows and exact step counts in their sidecars. Then stop
   offering work, drain outstanding requests and create `finalize` in
   that directory. Wait for every rank's `finalized-<pid>` marker and
   preserve each rank's trace hash and sidecar.
5. Run [the CPU analysis](analysis/calib_table.py) and
   [summary builder](analysis/calib_summary.py) against the same rank
   configuration and window smoke verdict. Apply the original task
   validators. They require a distinct measured process per configured
   worker and matching sidecar identities and trace digests. The gate
   recounts VERIFY events from their recorded modes and draft flags, and
   checks event times against the capture window. Durations and counts
   must agree with the table and summary. The evidence requires zero
   causality violations, zero missing kernel symbols, at most 5%
   unattributed or outside-forward duration relative to VERIFY kernel
   time, and a nonprovisional summary. TP labels are checked when present.
   Record graph attribution and rank labels separately when reporting
   the capture's scope.
   [Validator requirements](../readme.md#what-is-checked)

For capture-site attribution, relaunch a separate diagnostic arm with
`CALIB_MODE=capture`. The hook records construction from the first
`CUDAGraph.capture_begin`. It pauses after graph construction settles and
then collects an explicit steady replay window. Check that the replay
records actually contain the expected capture IDs using
[the capture attribution analyzer](analysis/capture_attrib.py). On the
archived SDK, the task records missing symbols at finalization as a known
failure mode and gives the corresponding Perfetto and code-object checks.
The capture-mode probe checks stop/start attribution and has its own
verdict. [Capture mode troubleshooting](../readme.md#traps-each-one-cost-time-in-the-history)

The [DeepSeek-V4.1 archived handoff](../../examples/dsv41-calibprof-c320-decode/README.md)
includes the rank-attribution table and offline family reproduction. Its
original site harness and raw GPU traces remain external. To compare
stock and fork capture fidelity, collect both on the same allocated node,
image, shape, occupancy and graph policy, with profiler-off baseline
measurements separately. The supplied smoke verifies tool operation.
The archived GLM live Torch, Muse fork and DeepSeek fork observations
come from distinct serving trials.
