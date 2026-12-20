# DeepSeek-V4.1 Flash k39 f05 serving

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:capacity` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original deepseek-v4-1-flash experiment collection by llying.

## Run and environment

1P1D on 4 MI355X (P DP2 + D DP2, TP1), k39 includes D A4W4 with FP4 dispatch and P32k step/GMU .93; C1152; relevant runtime fixes inherited.

Original run identities: `f05-k39-c1152`.

## Results

Independent AUS reproduction k39 @C1152 scored 820,846 tok/s/GPU; 95,475 completed requests, 11,829,343,212 input and 89,164,446 output tokens, benchmark duration3629.945160192s over4 GPUs; raw score arithmetic 820,846.3. P waits/rank64.134/62.702, D running381.228/380.746; server histogram count95,920. Compare client and server windows.

Comparison: Cross-cluster reproduction of Crusoe F/060827,487 and H/030828,090, no same-node isolated single-knob attribution.

Validation: Raw f05 GSM8K194/200, each needle length16k/64k/128k32/32, score error_summary empty. See run-census.json; original commands and runtime logs. Simulated acceptance contract as tested.

### Retained output and validation examples

- [001-gsm8k.jsonl](content/items/artifacts/001-gsm8k.jsonl)
- [002-needle128k.jsonl](content/items/artifacts/002-needle128k.jsonl)
- [003-needle16k.jsonl](content/items/artifacts/003-needle16k.jsonl)
- [004-needle64k.jsonl](content/items/artifacts/004-needle64k.jsonl)
- [011-compare.txt](content/items/artifacts/011-compare.txt)
- [014-steplog.txt](content/items/artifacts/014-steplog.txt)
- [023-steps-r0-10459.csv.gz](content/items/artifacts/023-steps-r0-10459.csv.gz)
- [024-steps-r0-498.csv.gz](content/items/artifacts/024-steps-r0-498.csv.gz)
- [025-steps-r1-10462.csv.gz](content/items/artifacts/025-steps-r1-10462.csv.gz)
- [026-steps-r1-501.csv.gz](content/items/artifacts/026-steps-r1-501.csv.gz)
- [027-steps-r0-481.csv.gz](content/items/artifacts/027-steps-r0-481.csv.gz)
- [028-steps-r1-482.csv.gz](content/items/artifacts/028-steps-r1-482.csv.gz)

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

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `${WIKI_PATH_001} profile --url http://192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer ${WIKI_PATH_002} --concurrency 1152 --benchmark-d` | [005-benchmark_command.txt](content/items/artifacts/005-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer ${WIKI_PATH_002} --concurrency 1152 --benchmark-duration 3600 --failed-request-threshol` | [005-benchmark_command.txt](content/items/artifacts/005-benchmark_command.txt) (line 1) |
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
| `WIKI_PATH_013` | `source ${WIKI_PATH_013}` | [010-arm.sh](content/items/artifacts/010-arm.sh) (line 6) |
| `WIKI_PATH_014` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [010-arm.sh](content/items/artifacts/010-arm.sh) (line 13) |
| `WIKI_PATH_015` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [010-arm.sh](content/items/artifacts/010-arm.sh) (line 13) |
| `WIKI_PATH_016` | ` MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_016} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIK` | [017-decode.cmd](content/items/artifacts/017-decode.cmd) (line 2) |
| `WIKI_PATH_017` | `6} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_017} ABRT_BT_DIR=${WIKI_PATH_018} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOL` | [017-decode.cmd](content/items/artifacts/017-decode.cmd) (line 2) |
| `WIKI_PATH_018` | ` VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_017} ABRT_BT_DIR=${WIKI_PATH_018} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY=1` | [017-decode.cmd](content/items/artifacts/017-decode.cmd) (line 2) |
| `WIKI_PATH_019` | `VPD_D_A4W4_MIN_TOKENS=513 VPD_D_A4W4_QUANT=triton AITER_CONFIG_FMOE=${WIKI_PATH_019} VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576 VPD_STEPLOG_DIR=${WIKI_P` | [017-decode.cmd](content/items/artifacts/017-decode.cmd) (line 2) |
| `WIKI_PATH_025` | ` MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_025} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock VL` | [020-prefill.cmd](content/items/artifacts/020-prefill.cmd) (line 2) |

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
- [023-steps-r0-10459.csv.gz](content/items/artifacts/023-steps-r0-10459.csv.gz)
- [024-steps-r0-498.csv.gz](content/items/artifacts/024-steps-r0-498.csv.gz)
- [025-steps-r1-10462.csv.gz](content/items/artifacts/025-steps-r1-10462.csv.gz)
- [026-steps-r1-501.csv.gz](content/items/artifacts/026-steps-r1-501.csv.gz)
- [027-steps-r0-481.csv.gz](content/items/artifacts/027-steps-r0-481.csv.gz)
- [028-steps-r1-482.csv.gz](content/items/artifacts/028-steps-r1-482.csv.gz)
- [029-tcp-counters.txt.gz](content/items/artifacts/029-tcp-counters.txt.gz)
- [030-LOG-AUS-1202.zh-CN.md](content/items/artifacts/030-LOG-AUS-1202.zh-CN.md)
- [031-LOG.zh-CN.md](content/items/artifacts/031-LOG.zh-CN.md)
