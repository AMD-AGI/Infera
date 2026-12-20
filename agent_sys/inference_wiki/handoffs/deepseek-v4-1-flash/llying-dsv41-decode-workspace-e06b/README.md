# DeepSeek-V4.1 Flash decode workspace e06b

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:capacity` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original deepseek-v4-1-flash experiment collection by llying.

## Run and environment

DSv4.1 Flash, vLLM, MI355X. Preserve the original workload, graph/MTP mode, stage and measurement boundary.

Original run identities: `e05-c22-c896-n01`, `e06b-c30-dmnbt-c896-n10`.

## Results

Decode max-num-batched-tokens 4096 increased usable D KV memory 87.6 -> 96.47 GiB, tokens per rank 42.98M -> 63.09M as reported (source notes token-accounting scope), D KV p90 0.976 -> 0.868. e06b 685,292 vs e05 674,919 cross-node reference only.

Comparison: e05 before vs e06b after on different nodes, comparable config except D workspace cap/priming state; capacity observation at startup is the admitted boundary.

Validation: Prior post-fix c22 gate context; e06b completed rc=0 and no deadlock; both exports contain InvalidInferenceResultError entries, so no isolated throughput/quality claim. Keep real metric/quality boundary.

### Retained output and validation examples

- [008-compare.txt](content/items/artifacts/008-compare.txt)
- [011-steplog.txt](content/items/artifacts/011-steplog.txt)
- [027-compare.txt](content/items/artifacts/027-compare.txt)
- [030-steplog.txt](content/items/artifacts/030-steplog.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-c30-dmnbt-np.sh](content/items/artifacts/001-c30-dmnbt-np.sh)
- [002-benchmark_command.txt](content/items/artifacts/002-benchmark_command.txt)
- [005-runtime.env](content/items/artifacts/005-runtime.env)
- [007-arm.sh](content/items/artifacts/007-arm.sh)
- [013-arm.sh](content/items/artifacts/013-arm.sh)
- [014-decode.cmd](content/items/artifacts/014-decode.cmd)
- [017-prefill.cmd](content/items/artifacts/017-prefill.cmd)
- [021-benchmark_command.txt](content/items/artifacts/021-benchmark_command.txt)
- [024-runtime.env](content/items/artifacts/024-runtime.env)
- [026-arm.sh](content/items/artifacts/026-arm.sh)
- [032-arm.sh](content/items/artifacts/032-arm.sh)
- [033-decode.cmd](content/items/artifacts/033-decode.cmd)
- [036-prefill.cmd](content/items/artifacts/036-prefill.cmd)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `source ${WIKI_PATH_001}` | [001-c30-dmnbt-np.sh](content/items/artifacts/001-c30-dmnbt-np.sh) (line 4) |
| `WIKI_PATH_002` | `${WIKI_PATH_002} profile --url http://192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer ${WIKI_PATH_003} --concurrency 896 --benchmark-du` | [002-benchmark_command.txt](content/items/artifacts/002-benchmark_command.txt) (line 1) |
| `WIKI_PATH_003` | `192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer ${WIKI_PATH_003} --concurrency 896 --benchmark-duration 3600 --failed-request-threshold` | [002-benchmark_command.txt](content/items/artifacts/002-benchmark_command.txt) (line 1) |
| `WIKI_PATH_004` | `:31300/metrics http://192.0.2.1:31301/metrics --output-artifact-dir ${WIKI_PATH_004} --public-dataset semianalysis_cc_traces_weka_062126` | [002-benchmark_command.txt](content/items/artifacts/002-benchmark_command.txt) (line 1) |
| `WIKI_PATH_005` | `INFMAX_CONTAINER_WORKSPACE=${WIKI_PATH_005}` | [005-runtime.env](content/items/artifacts/005-runtime.env) (line 1) |
| `WIKI_PATH_006` | `RESULT_DIR=${WIKI_PATH_006}` | [005-runtime.env](content/items/artifacts/005-runtime.env) (line 14) |
| `WIKI_PATH_007` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_007}` | [005-runtime.env](content/items/artifacts/005-runtime.env) (line 16) |
| `WIKI_PATH_008` | `AIPERF_RUNTIME_DIR=${WIKI_PATH_008}` | [005-runtime.env](content/items/artifacts/005-runtime.env) (line 54) |
| `WIKI_PATH_009` | `HF_HOME=${WIKI_PATH_009}` | [005-runtime.env](content/items/artifacts/005-runtime.env) (line 55) |
| `WIKI_PATH_010` | `HF_HUB_CACHE=${WIKI_PATH_010}` | [005-runtime.env](content/items/artifacts/005-runtime.env) (line 56) |
| `WIKI_PATH_011` | `MPLCONFIGDIR=${WIKI_PATH_011}` | [005-runtime.env](content/items/artifacts/005-runtime.env) (line 57) |
| `WIKI_PATH_012` | `XDG_CACHE_HOME=${WIKI_PATH_012}` | [005-runtime.env](content/items/artifacts/005-runtime.env) (line 58) |
| `WIKI_PATH_013` | `source ${WIKI_PATH_013}` | [007-arm.sh](content/items/artifacts/007-arm.sh) (line 7) |
| `WIKI_PATH_014` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [007-arm.sh](content/items/artifacts/007-arm.sh) (line 13) |
| `WIKI_PATH_015` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [007-arm.sh](content/items/artifacts/007-arm.sh) (line 13) |
| `WIKI_PATH_016` | ` MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_016} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIK` | [014-decode.cmd](content/items/artifacts/014-decode.cmd) (line 2) |
| `WIKI_PATH_017` | `6} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_017} ABRT_BT_DIR=${WIKI_PATH_018} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOL` | [014-decode.cmd](content/items/artifacts/014-decode.cmd) (line 2) |
| `WIKI_PATH_018` | ` VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_017} ABRT_BT_DIR=${WIKI_PATH_018} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY=1` | [014-decode.cmd](content/items/artifacts/014-decode.cmd) (line 2) |
| `WIKI_PATH_025` | ` MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_025} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock VL` | [017-prefill.cmd](content/items/artifacts/017-prefill.cmd) (line 2) |
| `WIKI_PATH_027` | `:31300/metrics http://192.0.2.2:31301/metrics --output-artifact-dir ${WIKI_PATH_027} --public-dataset semianalysis_cc_traces_weka_062126` | [021-benchmark_command.txt](content/items/artifacts/021-benchmark_command.txt) (line 1) |
| `WIKI_PATH_028` | `RESULT_DIR=${WIKI_PATH_028}` | [024-runtime.env](content/items/artifacts/024-runtime.env) (line 14) |
| `WIKI_PATH_029` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_029}` | [024-runtime.env](content/items/artifacts/024-runtime.env) (line 16) |
| `WIKI_PATH_030` | `# arm ${WIKI_PATH_030}` | [026-arm.sh](content/items/artifacts/026-arm.sh) (line 1) |
| `WIKI_PATH_031` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_031}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_032} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [026-arm.sh](content/items/artifacts/026-arm.sh) (line 11) |
| `WIKI_PATH_032` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_031}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_032} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [026-arm.sh](content/items/artifacts/026-arm.sh) (line 11) |
| `WIKI_PATH_033` | ` MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_033} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIK` | [033-decode.cmd](content/items/artifacts/033-decode.cmd) (line 2) |
| `WIKI_PATH_034` | `3} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_034} ABRT_BT_DIR=${WIKI_PATH_035} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOL` | [033-decode.cmd](content/items/artifacts/033-decode.cmd) (line 2) |
| `WIKI_PATH_035` | ` VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_034} ABRT_BT_DIR=${WIKI_PATH_035} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY=1` | [033-decode.cmd](content/items/artifacts/033-decode.cmd) (line 2) |
| `WIKI_PATH_038` | ` MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_038} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock VL` | [036-prefill.cmd](content/items/artifacts/036-prefill.cmd) (line 2) |

## Limitations

Actual two-run capacity report. Public result is measured capacity, independent score is context.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-c30-dmnbt-np.sh](content/items/artifacts/001-c30-dmnbt-np.sh)
- [002-benchmark_command.txt](content/items/artifacts/002-benchmark_command.txt)
- [003-profile_export_aiperf.json](content/items/artifacts/003-profile_export_aiperf.json)
- [005-runtime.env](content/items/artifacts/005-runtime.env)
- [006-server_metrics_export.csv](content/items/artifacts/006-server_metrics_export.csv)
- [007-arm.sh](content/items/artifacts/007-arm.sh)
- [008-compare.txt](content/items/artifacts/008-compare.txt)
- [009-kfd-evictions.txt](content/items/artifacts/009-kfd-evictions.txt)
- [010-slow-steps.txt](content/items/artifacts/010-slow-steps.txt)
- [011-steplog.txt](content/items/artifacts/011-steplog.txt)
- [012-umbp-avail.txt](content/items/artifacts/012-umbp-avail.txt)
- [013-arm.sh](content/items/artifacts/013-arm.sh)
- [014-decode.cmd](content/items/artifacts/014-decode.cmd)
- [015-decode.log.gz](content/items/artifacts/015-decode.log.gz)
- [016-host-telemetry.txt.gz](content/items/artifacts/016-host-telemetry.txt.gz)
- [017-prefill.cmd](content/items/artifacts/017-prefill.cmd)
- [018-prefill.log.gz](content/items/artifacts/018-prefill.log.gz)
- [019-smoke-golden.json](content/items/artifacts/019-smoke-golden.json)
- [020-tcp-counters.txt.gz](content/items/artifacts/020-tcp-counters.txt.gz)
- [021-benchmark_command.txt](content/items/artifacts/021-benchmark_command.txt)
- [022-profile_export_aiperf.json](content/items/artifacts/022-profile_export_aiperf.json)
- [024-runtime.env](content/items/artifacts/024-runtime.env)
- [025-server_metrics_export.csv](content/items/artifacts/025-server_metrics_export.csv)
- [026-arm.sh](content/items/artifacts/026-arm.sh)
- [027-compare.txt](content/items/artifacts/027-compare.txt)
- [028-kfd-evictions.txt](content/items/artifacts/028-kfd-evictions.txt)
- [029-slow-steps.txt](content/items/artifacts/029-slow-steps.txt)
- [030-steplog.txt](content/items/artifacts/030-steplog.txt)
- [031-umbp-avail.txt](content/items/artifacts/031-umbp-avail.txt)
- [032-arm.sh](content/items/artifacts/032-arm.sh)
- [033-decode.cmd](content/items/artifacts/033-decode.cmd)
- [034-decode.log.gz](content/items/artifacts/034-decode.log.gz)
- [035-host-telemetry.txt.gz](content/items/artifacts/035-host-telemetry.txt.gz)
- [036-prefill.cmd](content/items/artifacts/036-prefill.cmd)
- [037-prefill.log.gz](content/items/artifacts/037-prefill.log.gz)
- [038-smoke-golden.json](content/items/artifacts/038-smoke-golden.json)
- [039-tcp-counters.txt.gz](content/items/artifacts/039-tcp-counters.txt.gz)
