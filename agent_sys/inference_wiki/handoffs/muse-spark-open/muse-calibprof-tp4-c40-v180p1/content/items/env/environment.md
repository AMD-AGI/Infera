# Environment — calibprof-tp4-c40-v180p1 (2026-11-13, UTC)

| what | value |
|---|---|
| node | historical cluster-historical-a node, historical cluster `cluster-historical-b`, agentx historical job (pool grant, stop_by 13:46Z) |
| GPUs | MI355X x8 (gfx950); server on 0-3, smoke on GPU 7 |
| time | build finished 07:37Z; smoke 07:39Z; server up 07:46:42Z; window 08:00:3xZ; finalized 08:01Z; stopped 08:03:51Z |
| server image | `lmsysorg/sglang-rocm:muse-spark-open-mi355-1106@sha256:d231181df079a5b271a0459d024492c84a36caf8cb26ee019abad29e17eea4d2` |
| image facts (build.log) | ROCm 7.2.0; image rocprofiler-sdk 1.1.0; torch 2.9.1+rocm7.2.0; Python 3.10.12; cmake 4.3.4; image has `/usr/lib/python3.10/sitecustomize.py` (our hook chains it) |
| profiler source | github.com/jiejingzhangamd/rocm-systems, branch `diag/rocm72-capture-node-map-v35`, commit `ae7c95f4aa81330c1c5e05a5ee3ebc7977d8496b`; packed tree sha256 `8d61dd3c052dce9ec594f2840ad0dcf9003614d1e7ad396f876ebf17b20bf863` |
| build | in a GPU-less container of the server image; `-DROCPROFILER_BUILD_TESTS=ON -DGPU_TARGETS=gfx950`; libdw-dev apt-installed in the container; SDK 1.5.0 |
| binaries (BUILD_OK) | `librocprofiler-sdk.so` a1acf113ae0cc73e8b58cc040b67eda9c5db821dd0378838deb7f1b17d599eae; `librocprofiler-sdk-json-tool.so` e79b5ca4e0b52da0f083078353bf6270f88ec5cd0d8bd04657382e1084db5c75 (node disk `historical-archive/artifact`) |
| server stack | 1106 TP4/EP4 C40 recipe + `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` + FOOWW (`kit/config/calibprof-tp4-c40-v180p1.json`) |
| profiler env | json-tool via `ROCP_TOOL_LIBRARIES`; contexts HIP_API_BUFFERED, KERNEL_DISPATCH_BUFFERED, CODE_OBJECT; `ROCPROFILER_QUEUE_INTERPOSITION=0`; `ROCPROFILER_EXPERIMENTAL_GRAPH_COPYBUFFER=1`; `ROCPROFILER_EXPERIMENTAL_WRAP_SAFE_INTERCEPT_BATCH=1`; strict window and EVENT_* diagnostics OFF; hook `CALIB_MODE=window CALIB_STEPS=20` |
| load | AgentX replay client, C40, 900 s screen mode (unscored), dataset `semianalysisai/cc-traces-weka-062126` @ `23f152f6f0f9399a85901b89a6458def0ef16729` |
| weights | Muse HF main `c7bc74fd64371315a091bc15f9723882eead0dc1`, DFlash draft `46c90f412549c472941a68382d91a99e5e6372a0`, node disk |
| harness | `muse_agentx_opt_20261027.packup_20261112/scripts/` (server_launch.py, wait_then_client.py, client_launch.py, stop_owned.py, lease_budget.py) |

## External artefacts (not in this handoff, sizes)
- Rank traces (4 x ~108 MB) + pftrace, all process traces: `historical-archive/artifact` (496 MB); sha256 in `result/traces.sha256` and `result/all_process_traces.sha256`.
- Server log: `historical-archive/artifact` (+ docker.log).
- Smoke traces (9 MB each): node disk `.../calib_profiler/out/smoke-20261113T073910Z/`.
