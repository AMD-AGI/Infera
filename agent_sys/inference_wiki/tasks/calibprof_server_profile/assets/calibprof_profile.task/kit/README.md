# Calibrated capture kit

The archived source pin in [stage.HEAD.txt](stage.HEAD.txt) is the historical
ROCm SDK fork revision used by the original Muse task. Preserve that revision
and the profiler build, image and driver identities when reproducing the
historical procedure. Inspect the public fork and the graph attribution change
before selecting the equivalent workflow for a different serving image.
[Historical SDK pin](https://github.com/jiejingzhangamd/rocm-systems/commit/ae7c95f4aa81330c1c5e05a5ee3ebc7977d8496b)
· [ROCm graph attribution change](https://github.com/ROCm/rocm-systems/pull/14887)
· [ROCm profiling documentation](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html)

1. Copy the kit to a campaign artifact directory, set `R` to that copy and
   clone the linked fork to `$R/repo`. Run `prep_source.sh` there.
   Record `stage.HEAD.txt` and the source archive digest.
2. Stage source and build output on approved node-local storage under
   `src/`, `build/` and `logs/`. Mount that directory at
   `/agent-sys-workspace/local/calib_profiler` and the staged kit at
   `/agent-sys-workspace/runtime/calib_profiler` inside the pinned serving image.
   Set `CALIBPROF_LOCAL_DIR` and `CALIBPROF_KIT_DIR` on both build and smoke
   invocations if alternate container mount destinations are used.
   Unpack the verified source archive into `src/`. Set `SRC_SUB=src`,
   `SRC_SHA256` to the digest and `JOBS` to the approved build parallelism.
   Execute `node/in_container_build.sh` and require both hashes in `BUILD_OK`.
3. On one allocated idle GPU, use the same mounts and image. Set `OUT` to a
   writable artifact path inside the container and run
   `node/in_container_smoke.sh`. Require a window-mode PASS from
   `smoke/validate_probe.py`. Treat native and stock traces as diagnostics.
4. Supply the serving harness passed to the task. The archived site scheduler,
   launch wrappers and site-specific configuration files stay private.
   Check the selected topology with
   `python3 -I analysis/calib_topology.py "$SERVER_CONFIG"` from the kit.
   Launch and warm the compatible server and load using the harness. Add
   this kit's `hook/` on the worker's Python path, set
   `LD_LIBRARY_PATH=<sdk-build>/lib:/opt/rocm/lib`, point
   `ROCPROFILER_REGISTER_LIBRARY` and `ROCP_TOOL_LIBRARIES` at the built SDK
   and JSON tool, and select HIP API, dispatch and code-object context.
   Set `CALIB_ENABLE=1`, `CALIB_SDK_BUILD=<sdk-build>`,
   `CALIB_MODE=window`, `CALIB_STEPS=20` and a new writable
   `CALIB_TRACE_DIR` in each worker. Before measured load, require the
   [startup acknowledgement](live-profiling.md#live-capture-with-the-calibrated-fork)
   and the intended libraries in the worker logs.
5. Capture a stable window via the `start_window` file, stop offering load,
   drain, and create `finalize`. Preserve each expected TP × DP rank's closed
   window, finalization marker and raw trace hash. Retain the exact server
   configuration with the result. Run `analysis/calib_table.py` and
   `analysis/calib_summary.py` and use the original task validators.
6. Exercise the original offline parser and smoke gates with
   `python3 analysis/selftest.py "$ARTIFACT_ROOT/calib-selftest"`.
   This test uses synthetic trace documents.

The task checks the recorded forward events, process identities, causality,
unassigned time, symbol coverage and summary status. For a different runtime,
verify that the hook's instrumented functions represent the served forward
modes, each process enters the same window and the SDK trace schema is supported.
The deployment and result carry separate state and qualification.
