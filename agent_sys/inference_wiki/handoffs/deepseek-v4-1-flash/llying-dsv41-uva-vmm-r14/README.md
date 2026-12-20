# DeepSeek-V4.1 Flash uva vmm r14

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:memory` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original deepseek-v4-1-flash experiment collection by llying.

## Run and environment

DSv4.1 Flash, vLLM, MI355X. Preserve the original workload, graph/MTP mode, stage and measurement boundary.

Original run identities: `R10b pd1p1d-c704-r4-hipvmm-1124T2201`, `R14 pd1p1d-c704-r4-hipvmm-1125T1617`.

## Results

Engine worker UvaBuffer switched to HIP VMM, 4.4 GB ->12–146 MB userptr. In R14 scored window 0 own engine evictions despite co-tenant 2.2M page migrations; score 503,150 vs R10b494,398 (within variability, stable). UMBP unavailable 0s.

Comparison: R10b reference and R14 run; direct host registration/event observations; no isolated throughput claim.

Validation: Same earlier qualified r4-hipvmm recipe and VMM allocation fix; recorded GATE=0 carried prior gate. Original R14 summary, comparison, score JSON and KFD analysis retained. Userptr reduction itself is from source report.

### Retained output and validation examples

- [009-compare.txt](content/items/artifacts/009-compare.txt)
- [011-steplog.txt](content/items/artifacts/011-steplog.txt)
- [019-summary.txt](content/items/artifacts/019-summary.txt)
- [023-compare.txt](content/items/artifacts/023-compare.txt)
- [026-steplog.txt](content/items/artifacts/026-steplog.txt)
- [028-compare-r10b.txt](content/items/artifacts/028-compare-r10b.txt)
- [030-summary.txt](content/items/artifacts/030-summary.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-uva_vmm.pth](content/items/artifacts/001-uva_vmm.pth)
- [002-uva_vmm.py](content/items/artifacts/002-uva_vmm.py)
- [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt)
- [006-runtime.env](content/items/artifacts/006-runtime.env)
- [008-arm.sh](content/items/artifacts/008-arm.sh)
- [012-arm.sh](content/items/artifacts/012-arm.sh)
- [013-decode.cmd](content/items/artifacts/013-decode.cmd)
- [016-prefill.cmd](content/items/artifacts/016-prefill.cmd)
- [022-arm.sh](content/items/artifacts/022-arm.sh)
- [031-test_uva_vmm.sbatch](content/items/artifacts/031-test_uva_vmm.sbatch)
- [032-uva_vmm_test.py](content/items/artifacts/032-uva_vmm_test.py)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `${WIKI_PATH_001} profile --url http://192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer ${WIKI_PATH_002} --concurrency 704 --benchmark-du` | [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer ${WIKI_PATH_002} --concurrency 704 --benchmark-duration 3600 --failed-request-threshold` | [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt) (line 1) |
| `WIKI_PATH_003` | `:31300/metrics http://192.0.2.1:31301/metrics --output-artifact-dir ${WIKI_PATH_003} --public-dataset semianalysis_cc_traces_weka_062126` | [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt) (line 1) |
| `WIKI_PATH_004` | `INFMAX_CONTAINER_WORKSPACE=${WIKI_PATH_004}` | [006-runtime.env](content/items/artifacts/006-runtime.env) (line 1) |
| `WIKI_PATH_005` | `RESULT_DIR=${WIKI_PATH_005}` | [006-runtime.env](content/items/artifacts/006-runtime.env) (line 14) |
| `WIKI_PATH_006` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_006}` | [006-runtime.env](content/items/artifacts/006-runtime.env) (line 16) |
| `WIKI_PATH_007` | `AIPERF_RUNTIME_DIR=${WIKI_PATH_007}` | [006-runtime.env](content/items/artifacts/006-runtime.env) (line 54) |
| `WIKI_PATH_008` | `HF_HOME=${WIKI_PATH_008}` | [006-runtime.env](content/items/artifacts/006-runtime.env) (line 55) |
| `WIKI_PATH_009` | `HF_HUB_CACHE=${WIKI_PATH_009}` | [006-runtime.env](content/items/artifacts/006-runtime.env) (line 56) |
| `WIKI_PATH_010` | `MPLCONFIGDIR=${WIKI_PATH_010}` | [006-runtime.env](content/items/artifacts/006-runtime.env) (line 57) |
| `WIKI_PATH_011` | `XDG_CACHE_HOME=${WIKI_PATH_011}` | [006-runtime.env](content/items/artifacts/006-runtime.env) (line 58) |
| `WIKI_PATH_012` | `# arm ${WIKI_PATH_012}` | [008-arm.sh](content/items/artifacts/008-arm.sh) (line 1) |
| `WIKI_PATH_013` | `source ${WIKI_PATH_013}` | [008-arm.sh](content/items/artifacts/008-arm.sh) (line 8) |
| `WIKI_PATH_014` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015})` | [008-arm.sh](content/items/artifacts/008-arm.sh) (line 13) |
| `WIKI_PATH_015` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015})` | [008-arm.sh](content/items/artifacts/008-arm.sh) (line 13) |
| `WIKI_PATH_016` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_016}","torch_profiler_with_stack":false}')` | [008-arm.sh](content/items/artifacts/008-arm.sh) (line 14) |
| `WIKI_PATH_017` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_017}","torch_profiler_with_stack":false}')` | [008-arm.sh](content/items/artifacts/008-arm.sh) (line 15) |
| `WIKI_PATH_018` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_018} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 VPD_STEPLOG_DIR=` | [013-decode.cmd](content/items/artifacts/013-decode.cmd) (line 2) |
| `WIKI_PATH_019` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_019}"\,\"torch_profiler_with_stack\":false\}` | [013-decode.cmd](content/items/artifacts/013-decode.cmd) (line 2) |
| `WIKI_PATH_027` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_027} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock VL` | [016-prefill.cmd](content/items/artifacts/016-prefill.cmd) (line 2) |
| `WIKI_PATH_028` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_028}"\,\"torch_profiler_with_stack\":false\}` | [016-prefill.cmd](content/items/artifacts/016-prefill.cmd) (line 2) |
| `WIKI_PATH_030` | `P_ENV_X+=(LD_PRELOAD=/usr/local/lib/libhip_gem_alloc.so:${WIKI_PATH_030} HOSTALLOC_LOG_DIR=${WIKI_PATH_031}) D_ENV_X+=(LD_PRELOAD=/usr/local/lib/libhip_gem` | [022-arm.sh](content/items/artifacts/022-arm.sh) (line 14) |
| `WIKI_PATH_031` | `sr/local/lib/libhip_gem_alloc.so:${WIKI_PATH_030} HOSTALLOC_LOG_DIR=${WIKI_PATH_031}) D_ENV_X+=(LD_PRELOAD=/usr/local/lib/libhip_gem_alloc.so:${WIKI_PATH_0` | [022-arm.sh](content/items/artifacts/022-arm.sh) (line 14) |
| `WIKI_PATH_032` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_032}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_033} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [022-arm.sh](content/items/artifacts/022-arm.sh) (line 15) |
| `WIKI_PATH_033` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_032}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_033} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [022-arm.sh](content/items/artifacts/022-arm.sh) (line 15) |
| `WIKI_PATH_034` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_034}","torch_profiler_with_stack":false}')` | [022-arm.sh](content/items/artifacts/022-arm.sh) (line 16) |
| `WIKI_PATH_035` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_035}","torch_profiler_with_stack":false}')` | [022-arm.sh](content/items/artifacts/022-arm.sh) (line 17) |
| `WIKI_PATH_036` | `File "${WIKI_PATH_036}", line 107, in &lt;module&gt;` | [023-compare.txt](content/items/artifacts/023-compare.txt) (line 37) |
| `WIKI_PATH_037` | `FileNotFoundError: [Errno 2] No such file or directory: '${WIKI_PATH_037}'` | [023-compare.txt](content/items/artifacts/023-compare.txt) (line 45) |
| `WIKI_PATH_038` | `#SBATCH -o ${WIKI_PATH_038}` | [031-test_uva_vmm.sbatch](content/items/artifacts/031-test_uva_vmm.sbatch) (line 12) |
| `WIKI_PATH_039` | `W=${WIKI_PATH_039}` | [031-test_uva_vmm.sbatch](content/items/artifacts/031-test_uva_vmm.sbatch) (line 16) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- R14 all raw hostalloc traces and per-rank command files not retained; source summary and earlier launch arm references establish stability evidence.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-uva_vmm.pth](content/items/artifacts/001-uva_vmm.pth)
- [002-uva_vmm.py](content/items/artifacts/002-uva_vmm.py)
- [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt)
- [004-profile_export_aiperf.json](content/items/artifacts/004-profile_export_aiperf.json)
- [006-runtime.env](content/items/artifacts/006-runtime.env)
- [007-server_metrics_export.csv](content/items/artifacts/007-server_metrics_export.csv)
- [008-arm.sh](content/items/artifacts/008-arm.sh)
- [009-compare.txt](content/items/artifacts/009-compare.txt)
- [010-slow-steps.txt](content/items/artifacts/010-slow-steps.txt)
- [011-steplog.txt](content/items/artifacts/011-steplog.txt)
- [012-arm.sh](content/items/artifacts/012-arm.sh)
- [013-decode.cmd](content/items/artifacts/013-decode.cmd)
- [014-decode.log.gz](content/items/artifacts/014-decode.log.gz)
- [015-host-telemetry.txt.gz](content/items/artifacts/015-host-telemetry.txt.gz)
- [016-prefill.cmd](content/items/artifacts/016-prefill.cmd)
- [017-prefill.log.gz](content/items/artifacts/017-prefill.log.gz)
- [018-smoke-golden.json](content/items/artifacts/018-smoke-golden.json)
- [019-summary.txt](content/items/artifacts/019-summary.txt)
- [020-tcp-counters.txt.gz](content/items/artifacts/020-tcp-counters.txt.gz)
- [021-umbp.txt](content/items/artifacts/021-umbp.txt)
- [022-arm.sh](content/items/artifacts/022-arm.sh)
- [023-compare.txt](content/items/artifacts/023-compare.txt)
- [024-kfd-evictions.txt](content/items/artifacts/024-kfd-evictions.txt)
- [025-slow-steps.txt](content/items/artifacts/025-slow-steps.txt)
- [026-steplog.txt](content/items/artifacts/026-steplog.txt)
- [027-umbp-avail.txt](content/items/artifacts/027-umbp-avail.txt)
- [028-compare-r10b.txt](content/items/artifacts/028-compare-r10b.txt)
- [029-profile_export_aiperf.json](content/items/artifacts/029-profile_export_aiperf.json)
- [030-summary.txt](content/items/artifacts/030-summary.txt)
- [031-test_uva_vmm.sbatch](content/items/artifacts/031-test_uva_vmm.sbatch)
- [032-uva_vmm_test.py](content/items/artifacts/032-uva_vmm_test.py)
