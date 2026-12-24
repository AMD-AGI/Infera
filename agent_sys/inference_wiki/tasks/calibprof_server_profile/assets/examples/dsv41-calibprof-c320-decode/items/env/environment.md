# Environment of the calibrated-profiler run v200c2 (2026-12-02)

Copied from the packup `dsv41_decode_kf_20261202.packup_20261204` (`environment.md`, `parts/1_measure/README.md`,
`parts/1_measure/notes.md`, `results/calib_v200c2/`). Nothing was re-probed for this handoff: the node was released at
2026-12-02 19:15Z, so every value below is the one recorded at run time or in the packup.

## Node and job
- Node: primary platform `node A`, 8x AMD Instinct MI355X (gfx950), an allocated scheduler partition.
- Allocated scheduler job, held 2026-12-02 13:10Z -> 19:15Z.
- Access: ssh to the primary platform login node (${LOGIN_HOST}) + `${NODE_EXEC} <job> -- ...` (via `${REMOTE}`).
- GPUs: P0 0-1, P1 2-3, D 4-7 (the profiled engine). Smoke GPU 7 (before the stack started).
- GAP: host amdgpu driver, GPU firmware, RDMA NIC driver/firmware, host CPU/RAM were not captured.

## Image and software (inside the container)
| item | value |
|---|---|
| image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` |
| image digest | `sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d` |
| sglang | 5d521f0d2a (`sglang==1.0.0.dev20261201+g5d521f0d2a`) |
| aiter | 581579ab51ca26ddd4a08a6aa6aa983a78aaf276 |
| torch | 2.11.0+rocm10.0.0 (HIP 7.15.26333, from build.log) |
| ROCm | 10.0.0, TheRock wheels `_rocm_sdk_core` / `_rocm_sdk_devel` under /opt/venv/lib/python3.12/site-packages |
| python | 3.12.3 |
| image rocprofiler-sdk | /opt/rocm/lib/librocprofiler-sdk.so.1 (1.3.5 symlink, build.log "image facts") |
| cmake in image | 4.3.4 (build.log) |

## Calibrated profiler (fork)
- Repo: `${FORK_URL}`, branch `diag/rocm72-capture-node-map-v35`,
  commit `ae7c95f4aa81330c1c5e05a5ee3ebc7977d8496b` (`items/kit/stage.HEAD.txt`). Superset of 8bc27cb0, the commit the
  team validated on ROCm 10 (kit STUDY.md 2.1).
- Packed source: `rocprof-sdk-src.tar.gz`, 68,698,391 B, sha256
  `cf0f8e17ae99a8c841acf6166c91bc3989092e2e1605e49c7b78c99e793baf61` (`items/kit/stage/SHA256`); NFS copy
  `${NFS_ROOT}/dsv41_decode_kf/calib_profiler/stage/rocprof-sdk-src.tar.gz`.
- Build: GPU-less container from the image above (`node/step0_build.sh` -> `node/in_container_build.sh`); log `build.log` here.
- BUILD_OK sha256s (`BUILD_OK` here):
  - `f336752ce269fb24d154b87c8d84ffe48cb5089bb1c2e2661b4d5e67cb312ffa  librocprofiler-sdk.so`
  - `1126d5c77faf3b3c894e4fe94716e02a4646b3a0ddbb952b17cc9f0636a12e5e  rocprofiler-sdk/librocprofiler-sdk-json-tool.so`
- Load path in the D engine: fork `librocprofiler-sdk.so.1.5.0` bind-mounted read-only over the wheel SDK
  (`_rocm_sdk_core/lib/librocprofiler-sdk.so.1` and `_rocm_sdk_devel/lib/librocprofiler-sdk.so.1`),
  ROCPROFILER_REGISTER_LIBRARY unset; hook booted by `hook_pth/zz_calib_boot.pth` with env from `hook_pth/calib_env.json`.

## Serving stack profiled
- 2P1D on one node: P TP2 DPA2 EP2 x2 (HiCache ratio 1.5), D TP4 attn-DP4 EP4, DSPARK block 5, simulated accept
  `SGLANG_SIMULATE_ACC_LEN=3.51`, mem 0.84, max-running-requests 1024, cuda-graph-max-bs-decode 256, sgl-router sticky
  (prefill) + power_of_two (decode), Mooncake over ionic_2, GEM allocator `gem_main_r10`, Engram GTT overlay.
- D launch command: `items/result/cmd_d0.txt`, where `${RUN_DIR}` stands for the container run mount (`/yihou/run` in
  `items/kit/pd_chain_v200c2/s3_pd_lib8.sh`). Launch chain: `items/kit/pd_chain_v200c2/` + NFS
  `${NFS_ROOT}/dsv41_vllm_pd_20261119/runs/chain`.
- Workload: AgentX c320, dataset `semianalysisai/cc-traces-weka-062126` (rev 23f152f6f0f9399a85901b89a6458def0ef16729).
- Model: `${SHARED_MODELS}/deepseek-ai/DeepSeek-V4.1-Flash`, staged to
  `${NODE_SCRATCH}/dsv41_ref_repro/models/DeepSeek-V4.1-Flash`.

## Repo
- infera branch `<internal dev branch>`; run-time HEAD `02a3ff5f880bb4be0e228e682e2f9b6a4557637a` (workspace untracked then);
  full kit committed at `626535bab` path `${OWNER_DIR}/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204`.

## Environment variable names in play (values in `items/kit/hook_pth/calib_env.json`, no secrets)
CALIB_ENABLE, CALIB_MODE, CALIB_STEPS, CALIB_MAX_WINDOW_S, CALIB_TRACE_DIR, CALIB_SDK_BUILD, ROCP_TOOL_LIBRARIES,
ROCPROFILER_TOOL_CONTEXTS, ROCPROFILER_QUEUE_INTERPOSITION, ROCPROFILER_EXPERIMENTAL_GRAPH_COPYBUFFER,
AITER_LOG_TUNED_CONFIG, LD_LIBRARY_PATH, HSA_NO_SCRATCH_RECLAIM, HSA_ENABLE_QUEUE_FAULT_MESSAGE,
HSA_USERPTR_FOR_PAGED_MEM, SGLANG_ENGRAM_HOST_GTT, SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT, SGLANG_SIMULATE_ACC_LEN.

`${NFS_ROOT}`, `${NODE_SCRATCH}`, `${FORK_URL}`, `${REMOTE}`, `${NODE_EXEC}` and the scheduler job id (`JOB`, written `<job>`)
are defined in the Required inputs section of `items/command`. `${SHARED_MODELS}` is the cluster's shared model store,
`${LOGIN_HOST}` the cluster login node, and `${OWNER_DIR}` the owner workspace directory in the Infera checkout that holds
`dsv41_decode_kf_20261202/` (find it with `git show --stat 626535bab | grep packup_20261204`). Node A is the node of this
run, node B that of the 2026-11-13 Muse run the kit was written for, and nodes C and D are other nodes named in the kit.
The original values are internal and not reproduced.

## Secrets (names and sources only)
Allocated scheduler SSH access (${LOGIN_HOST} + `${NODE_EXEC}`); Docker Hub anonymous pull of the public image; GitHub read access to
`<fork owner>/rocm-systems` (your own `gh` login). No value is in this handoff.
