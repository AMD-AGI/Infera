# DeepSeek-V4.1 Flash profiling intercept disabled e01

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:runtime` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original deepseek-v4-1-flash experiment collection by llying.

## Run and environment

C832 on 1P1D four MI355X; segmented graph executor retained, decode ROCPROFILER_REGISTER_ENABLED=0, e02 also disables prefill registration.

Original run identities: `e01-c20-dfix-c832-n01`, `e02-c22-noprof-c832-n01`.

## Results

Original after-fix e01 service completed654,623 tok/s/GPU; e02 with P registration also disabled completed 658,305 tok/s/GPU, a distinct successful serving observation. Source reports no decode hang through e01–e06b. Use these actual runs as stability confirmation, not the missing standalone ~59k step repro.

Comparison: Successful post-intervention operation; predecessor d05/d06 deadlock failure family described in source diagnosis, not an admitted score.

Validation: Raw e01 GSM8K197/200, all needles32/32, final score error_summary empty; e02 export also error_summary empty. Source no deaths/hangs.

### Retained output and validation examples

- [001-gsm8k.jsonl](content/items/artifacts/001-gsm8k.jsonl)
- [002-needle128k.jsonl](content/items/artifacts/002-needle128k.jsonl)
- [003-needle16k.jsonl](content/items/artifacts/003-needle16k.jsonl)
- [004-needle64k.jsonl](content/items/artifacts/004-needle64k.jsonl)
- [011-compare.txt](content/items/artifacts/011-compare.txt)
- [014-steplog.txt](content/items/artifacts/014-steplog.txt)
- [030-compare.txt](content/items/artifacts/030-compare.txt)
- [033-steplog.txt](content/items/artifacts/033-steplog.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [005-benchmark_command.txt](content/items/artifacts/005-benchmark_command.txt)
- [008-runtime.env](content/items/artifacts/008-runtime.env)
- [010-arm.sh](content/items/artifacts/010-arm.sh)
- [016-arm.sh](content/items/artifacts/016-arm.sh)
- [017-decode.cmd](content/items/artifacts/017-decode.cmd)
- [020-prefill.cmd](content/items/artifacts/020-prefill.cmd)
- [024-benchmark_command.txt](content/items/artifacts/024-benchmark_command.txt)
- [027-runtime.env](content/items/artifacts/027-runtime.env)
- [029-arm.sh](content/items/artifacts/029-arm.sh)
- [035-arm.sh](content/items/artifacts/035-arm.sh)
- [036-decode.cmd](content/items/artifacts/036-decode.cmd)
- [039-prefill.cmd](content/items/artifacts/039-prefill.cmd)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `${WIKI_PATH_001} profile --url http://192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer ${WIKI_PATH_002} --concurrency 832 --benchmark-du` | [005-benchmark_command.txt](content/items/artifacts/005-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer ${WIKI_PATH_002} --concurrency 832 --benchmark-duration 3600 --failed-request-threshold` | [005-benchmark_command.txt](content/items/artifacts/005-benchmark_command.txt) (line 1) |
| `WIKI_PATH_003` | `:31300/metrics http://192.0.2.1:31301/metrics --output-artifact-dir ${WIKI_PATH_003} --public-dataset semianalysis_cc_traces_weka_062126` | [005-benchmark_command.txt](content/items/artifacts/005-benchmark_command.txt) (line 1) |
| `WIKI_PATH_004` | `INFMAX_CONTAINER_WORKSPACE=${WIKI_PATH_004}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 1) |
| `WIKI_PATH_005` | `RESULT_DIR=${WIKI_PATH_005}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 14) |
| `WIKI_PATH_006` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_006}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 16) |
| `WIKI_PATH_007` | `AIPERF_RUNTIME_DIR=${WIKI_PATH_007}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 54) |
| `WIKI_PATH_008` | `HF_HOME=${WIKI_PATH_008}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 55) |
| `WIKI_PATH_009` | `HF_HUB_CACHE=${WIKI_PATH_009}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 56) |
| `WIKI_PATH_010` | `MPLCONFIGDIR=${WIKI_PATH_010}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 57) |
| `WIKI_PATH_011` | `XDG_CACHE_HOME=${WIKI_PATH_011}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 58) |
| `WIKI_PATH_012` | `# arm ${WIKI_PATH_012}` | [010-arm.sh](content/items/artifacts/010-arm.sh) (line 1) |
| `WIKI_PATH_013` | `source ${WIKI_PATH_013}` | [010-arm.sh](content/items/artifacts/010-arm.sh) (line 16) |
| `WIKI_PATH_014` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [010-arm.sh](content/items/artifacts/010-arm.sh) (line 22) |
| `WIKI_PATH_015` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [010-arm.sh](content/items/artifacts/010-arm.sh) (line 22) |
| `WIKI_PATH_016` | ` MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_016} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIK` | [017-decode.cmd](content/items/artifacts/017-decode.cmd) (line 2) |
| `WIKI_PATH_017` | `6} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_017} ABRT_BT_DIR=${WIKI_PATH_018} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOL` | [017-decode.cmd](content/items/artifacts/017-decode.cmd) (line 2) |
| `WIKI_PATH_018` | ` VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_017} ABRT_BT_DIR=${WIKI_PATH_018} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY=1` | [017-decode.cmd](content/items/artifacts/017-decode.cmd) (line 2) |
| `WIKI_PATH_026` | ` MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_026} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock VL` | [020-prefill.cmd](content/items/artifacts/020-prefill.cmd) (line 2) |
| `WIKI_PATH_028` | `:31300/metrics http://192.0.2.1:31301/metrics --output-artifact-dir ${WIKI_PATH_028} --public-dataset semianalysis_cc_traces_weka_062126` | [024-benchmark_command.txt](content/items/artifacts/024-benchmark_command.txt) (line 1) |
| `WIKI_PATH_029` | `RESULT_DIR=${WIKI_PATH_029}` | [027-runtime.env](content/items/artifacts/027-runtime.env) (line 14) |
| `WIKI_PATH_030` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_030}` | [027-runtime.env](content/items/artifacts/027-runtime.env) (line 16) |
| `WIKI_PATH_031` | `# arm ${WIKI_PATH_031}` | [029-arm.sh](content/items/artifacts/029-arm.sh) (line 1) |
| `WIKI_PATH_032` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_032}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_033} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [029-arm.sh](content/items/artifacts/029-arm.sh) (line 13) |
| `WIKI_PATH_033` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_032}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_033} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [029-arm.sh](content/items/artifacts/029-arm.sh) (line 13) |
| `WIKI_PATH_034` | ` MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_034} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIK` | [036-decode.cmd](content/items/artifacts/036-decode.cmd) (line 2) |
| `WIKI_PATH_035` | `4} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_035} ABRT_BT_DIR=${WIKI_PATH_036} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOL` | [036-decode.cmd](content/items/artifacts/036-decode.cmd) (line 2) |
| `WIKI_PATH_036` | ` VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_035} ABRT_BT_DIR=${WIKI_PATH_036} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY=1` | [036-decode.cmd](content/items/artifacts/036-decode.cmd) (line 2) |
| `WIKI_PATH_038` | ` MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_038} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock VL` | [039-prefill.cmd](content/items/artifacts/039-prefill.cmd) (line 2) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-gsm8k.jsonl](content/items/artifacts/001-gsm8k.jsonl)
- [002-needle128k.jsonl](content/items/artifacts/002-needle128k.jsonl)
- [003-needle16k.jsonl](content/items/artifacts/003-needle16k.jsonl)
- [004-needle64k.jsonl](content/items/artifacts/004-needle64k.jsonl)
- [005-benchmark_command.txt](content/items/artifacts/005-benchmark_command.txt)
- [006-profile_export_aiperf.json](content/items/artifacts/006-profile_export_aiperf.json)
- [008-runtime.env](content/items/artifacts/008-runtime.env)
- [009-server_metrics_export.csv](content/items/artifacts/009-server_metrics_export.csv)
- [010-arm.sh](content/items/artifacts/010-arm.sh)
- [011-compare.txt](content/items/artifacts/011-compare.txt)
- [012-kfd-evictions.txt](content/items/artifacts/012-kfd-evictions.txt)
- [013-slow-steps.txt](content/items/artifacts/013-slow-steps.txt)
- [014-steplog.txt](content/items/artifacts/014-steplog.txt)
- [015-umbp-avail.txt](content/items/artifacts/015-umbp-avail.txt)
- [016-arm.sh](content/items/artifacts/016-arm.sh)
- [017-decode.cmd](content/items/artifacts/017-decode.cmd)
- [018-decode.log.gz](content/items/artifacts/018-decode.log.gz)
- [019-host-telemetry.txt.gz](content/items/artifacts/019-host-telemetry.txt.gz)
- [020-prefill.cmd](content/items/artifacts/020-prefill.cmd)
- [021-prefill.log.gz](content/items/artifacts/021-prefill.log.gz)
- [022-smoke-golden.json](content/items/artifacts/022-smoke-golden.json)
- [023-tcp-counters.txt.gz](content/items/artifacts/023-tcp-counters.txt.gz)
- [024-benchmark_command.txt](content/items/artifacts/024-benchmark_command.txt)
- [025-profile_export_aiperf.json](content/items/artifacts/025-profile_export_aiperf.json)
- [027-runtime.env](content/items/artifacts/027-runtime.env)
- [028-server_metrics_export.csv](content/items/artifacts/028-server_metrics_export.csv)
- [029-arm.sh](content/items/artifacts/029-arm.sh)
- [030-compare.txt](content/items/artifacts/030-compare.txt)
- [031-kfd-evictions.txt](content/items/artifacts/031-kfd-evictions.txt)
- [032-slow-steps.txt](content/items/artifacts/032-slow-steps.txt)
- [033-steplog.txt](content/items/artifacts/033-steplog.txt)
- [034-umbp-avail.txt](content/items/artifacts/034-umbp-avail.txt)
- [035-arm.sh](content/items/artifacts/035-arm.sh)
- [036-decode.cmd](content/items/artifacts/036-decode.cmd)
- [037-decode.log.gz](content/items/artifacts/037-decode.log.gz)
- [038-host-telemetry.txt.gz](content/items/artifacts/038-host-telemetry.txt.gz)
- [039-prefill.cmd](content/items/artifacts/039-prefill.cmd)
- [040-prefill.log.gz](content/items/artifacts/040-prefill.log.gz)
- [041-smoke-golden.json](content/items/artifacts/041-smoke-golden.json)
- [042-tcp-counters.txt.gz](content/items/artifacts/042-tcp-counters.txt.gz)
- [043-LOG.zh-CN.md](content/items/artifacts/043-LOG.zh-CN.md)
- [044-decode-deadlock.zh-CN.md](content/items/artifacts/044-decode-deadlock.zh-CN.md)
