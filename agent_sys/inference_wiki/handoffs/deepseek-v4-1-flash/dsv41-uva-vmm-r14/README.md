# DeepSeek-V4.1 Flash vLLM worker UVA buffer in HIP VMM and userptr registration

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:memory` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Check whether VMM reduces per-worker user-pointer registration.

## Run and environment

DeepSeek-V4.1 Flash vLLM on MI355X, R10b and R14 at C704. The worker UvaBuffer changed to a HIP VMM allocation. The AgentX timing used simulated acceptance 3.51.

Original run identities: `R10b pd1p1d-c704-r4-hipvmm-1124T2201`, `R14 pd1p1d-c704-r4-hipvmm-1125T1617`.

## Results

Engine worker UvaBuffer switched to HIP VMM, 4.4 GB ->12–146 MB userptr. In R14 scored window 0 own engine evictions despite co-tenant 2.2M page migrations; score 503,150 vs R10b 494,398 (within variability, stable). UMBP unavailable 0s.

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

Compare R10b and R14 at C704. Verify the UvaBuffer allocation path, then separate worker eviction events from co-tenant migrations within each score window.

The R14 arm (022-arm.sh) runs the step recorder with VPD_STEPLOG_FLUSH_S and VPD_STEPLOG_BEGIN; 033-vpd_steplog.pth and 034-vpd_steplog.py are that version, committed before the run. The R10b run's earlier version is listed under Limitations.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher. Supply the allocation, working directory, partition, account, QoS and output path at submission. Replace placeholders before submitting the batch file.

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
- [033-vpd_steplog.pth](content/items/artifacts/033-vpd_steplog.pth)
- [034-vpd_steplog.py](content/items/artifacts/034-vpd_steplog.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `${WIKI_PATH_001} profile --url http://192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4` | [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `MODEL=${WIKI_PATH_002}` | [006-runtime.env](content/items/artifacts/006-runtime.env) (line 2) |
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
| `WIKI_PATH_018` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_018} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 VPD_STEPLOG_DI` | [013-decode.cmd](content/items/artifacts/013-decode.cmd) (line 2) |
| `WIKI_PATH_019` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_019}"\,\"torch_profiler_with_stack\":false\}` | [013-decode.cmd](content/items/artifacts/013-decode.cmd) (line 2) |
| `WIKI_PATH_027` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_027} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock` | [016-prefill.cmd](content/items/artifacts/016-prefill.cmd) (line 2) |
| `WIKI_PATH_028` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_028}"\,\"torch_profiler_with_stack\":false\}` | [016-prefill.cmd](content/items/artifacts/016-prefill.cmd) (line 2) |
| `WIKI_PATH_030` | `P_ENV_X+=(LD_PRELOAD=/usr/local/lib/libhip_gem_alloc.so:${WIKI_PATH_030} HOSTALLOC_LOG_DIR=${WIKI_PATH_031}) D_ENV_X+=(LD_PRELOAD=/usr/local/` | [022-arm.sh](content/items/artifacts/022-arm.sh) (line 14) |
| `WIKI_PATH_031` | `sr/local/lib/libhip_gem_alloc.so:${WIKI_PATH_030} HOSTALLOC_LOG_DIR=${WIKI_PATH_031}) D_ENV_X+=(LD_PRELOAD=/usr/local/lib/libhip_gem_alloc.so:${WIKI_PATH` | [022-arm.sh](content/items/artifacts/022-arm.sh) (line 14) |
| `WIKI_PATH_032` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_032}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_033} VPD_STEPLOG_FLUSH_S=0 VP` | [022-arm.sh](content/items/artifacts/022-arm.sh) (line 15) |
| `WIKI_PATH_033` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_032}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_033} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [022-arm.sh](content/items/artifacts/022-arm.sh) (line 15) |
| `WIKI_PATH_034` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_034}","torch_profiler_with_stack":false}')` | [022-arm.sh](content/items/artifacts/022-arm.sh) (line 16) |
| `WIKI_PATH_035` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_035}","torch_profiler_with_stack":false}')` | [022-arm.sh](content/items/artifacts/022-arm.sh) (line 17) |
| `WIKI_PATH_036` | `File "${WIKI_PATH_036}", line 107, in <module>` | [023-compare.txt](content/items/artifacts/023-compare.txt) (line 37) |
| `WIKI_PATH_037` | `FileNotFoundError: [Errno 2] No such file or directory: '${WIKI_PATH_037}'` | [023-compare.txt](content/items/artifacts/023-compare.txt) (line 45) |
| `WIKI_PATH_039` | `W=${WIKI_PATH_039}` | [031-test_uva_vmm.sbatch](content/items/artifacts/031-test_uva_vmm.sbatch) (line 16) |

## Limitations

R14 used a prior gate. Its host allocation and eviction observations do not establish a throughput improvement.

R14 all raw hostalloc traces and per-rank command files not retained; source summary and earlier launch arm references establish stability evidence.

Step recorder of the R10b run: VPD_STEPLOG_DIR loaded instr/vpd_steplog.py. The pinned revision's version, which adds VPD_STEPLOG_FLUSH_S and VPD_STEPLOG_BEGIN, was committed on 2026-11-25, after that run. The version committed before it is 301c5686ae6b5e6b0724aed2692e548690ba819c:contributor/vllm-1p1d-dsv41-cluster-a-20261123/instr/vpd_steplog.py:441f98863f2f050b7d91697d807e0a0893c7070e80aafc41407e99da6d30febf, loaded by 0462ce11e53aa923bf0ff7bae19e6c140f1f1f34:contributor/vllm-1p1d-dsv41-cluster-a-20261123/instr/vpd_steplog.pth:e061f0eb5f39dad0cd72d6d76809ecc637a5073afa9954a738326f2a8a517343.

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
- [033-vpd_steplog.pth](content/items/artifacts/033-vpd_steplog.pth)
- [034-vpd_steplog.py](content/items/artifacts/034-vpd_steplog.py)
