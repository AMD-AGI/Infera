# DeepSeek-V4.1 Flash router backlog r9b

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:runtime` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:router` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original deepseek-v4-1-flash experiment collection by llying.

## Run and environment

DSv4.1 Flash, vLLM, MI355X. Preserve the original workload, graph/MTP mode, stage and measurement boundary.

Original run identities: `R9 pd1p1d-c640-r4-hipvmm-1124T1927`, `R9b pd1p1d-c640-r4-hipvmm-1124T2015`.

## Results

R9 had 58 resets at warmup phase boundary with ListenOverflows/Drops +1,427 and SyncookiesFailed +58. R9b listener backlog 4096; first-wave+pressure warmup 7,085 requests, 0 errors, all relevant counters zero.

Comparison: Same r4-hipvmm config before/after listen() backlog LD_PRELOAD, distinct nodes. The mechanism is exact synchronized transport-counter evidence; comparison is stability at phase boundary, not total throughput.

Validation: R9 independent configuration gate GSM8K .960 and needles 32/32 all 3 lengths, kv-aware 8/8. R9b GATE=0 reuses same serving config; warmup passed. R9 failed serving arm is kept only as necessary concise counter control, never standalone positive record.

### Retained output and validation examples

- [002-gsm8k.jsonl](content/items/artifacts/002-gsm8k.jsonl)
- [003-needle128k.jsonl](content/items/artifacts/003-needle128k.jsonl)
- [004-needle16k.jsonl](content/items/artifacts/004-needle16k.jsonl)
- [005-needle64k.jsonl](content/items/artifacts/005-needle64k.jsonl)
- [010-compare.txt](content/items/artifacts/010-compare.txt)
- [019-summary.txt](content/items/artifacts/019-summary.txt)
- [028-compare.txt](content/items/artifacts/028-compare.txt)
- [030-steplog.txt](content/items/artifacts/030-steplog.txt)
- [038-summary.txt](content/items/artifacts/038-summary.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-listen_backlog.c](content/items/artifacts/001-listen_backlog.c)
- [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt)
- [008-runtime.env](content/items/artifacts/008-runtime.env)
- [009-arm.sh](content/items/artifacts/009-arm.sh)
- [012-arm.sh](content/items/artifacts/012-arm.sh)
- [013-decode.cmd](content/items/artifacts/013-decode.cmd)
- [016-prefill.cmd](content/items/artifacts/016-prefill.cmd)
- [022-benchmark_command.txt](content/items/artifacts/022-benchmark_command.txt)
- [025-runtime.env](content/items/artifacts/025-runtime.env)
- [027-arm.sh](content/items/artifacts/027-arm.sh)
- [031-arm.sh](content/items/artifacts/031-arm.sh)
- [032-decode.cmd](content/items/artifacts/032-decode.cmd)
- [035-prefill.cmd](content/items/artifacts/035-prefill.cmd)
- [041-pipeline9.sh](content/items/artifacts/041-pipeline9.sh)
- [042-run_opt7.sbatch](content/items/artifacts/042-run_opt7.sbatch)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `${WIKI_PATH_001} profile --url http://192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer ${WIKI_PATH_002} --concurrency 640 --benchmark-du` | [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer ${WIKI_PATH_002} --concurrency 640 --benchmark-duration 3600 --failed-request-threshold` | [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt) (line 1) |
| `WIKI_PATH_003` | `:31300/metrics http://192.0.2.1:31301/metrics --output-artifact-dir ${WIKI_PATH_003} --public-dataset semianalysis_cc_traces_weka_062126` | [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt) (line 1) |
| `WIKI_PATH_004` | `INFMAX_CONTAINER_WORKSPACE=${WIKI_PATH_004}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 1) |
| `WIKI_PATH_005` | `RESULT_DIR=${WIKI_PATH_005}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 14) |
| `WIKI_PATH_006` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_006}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 16) |
| `WIKI_PATH_007` | `AIPERF_RUNTIME_DIR=${WIKI_PATH_007}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 54) |
| `WIKI_PATH_008` | `HF_HOME=${WIKI_PATH_008}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 55) |
| `WIKI_PATH_009` | `HF_HUB_CACHE=${WIKI_PATH_009}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 56) |
| `WIKI_PATH_010` | `MPLCONFIGDIR=${WIKI_PATH_010}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 57) |
| `WIKI_PATH_011` | `XDG_CACHE_HOME=${WIKI_PATH_011}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 58) |
| `WIKI_PATH_012` | `# arm ${WIKI_PATH_012}` | [009-arm.sh](content/items/artifacts/009-arm.sh) (line 1) |
| `WIKI_PATH_013` | `source ${WIKI_PATH_013}` | [009-arm.sh](content/items/artifacts/009-arm.sh) (line 8) |
| `WIKI_PATH_014` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015})` | [009-arm.sh](content/items/artifacts/009-arm.sh) (line 13) |
| `WIKI_PATH_015` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015})` | [009-arm.sh](content/items/artifacts/009-arm.sh) (line 13) |
| `WIKI_PATH_016` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_016}","torch_profiler_with_stack":false}')` | [009-arm.sh](content/items/artifacts/009-arm.sh) (line 14) |
| `WIKI_PATH_017` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_017}","torch_profiler_with_stack":false}')` | [009-arm.sh](content/items/artifacts/009-arm.sh) (line 15) |
| `WIKI_PATH_018` | `File "${WIKI_PATH_018}", line 107, in &lt;module&gt;` | [010-compare.txt](content/items/artifacts/010-compare.txt) (line 2) |
| `WIKI_PATH_019` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_019} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 VPD_STEPLOG_DIR=` | [013-decode.cmd](content/items/artifacts/013-decode.cmd) (line 2) |
| `WIKI_PATH_020` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_020}"\,\"torch_profiler_with_stack\":false\}` | [013-decode.cmd](content/items/artifacts/013-decode.cmd) (line 2) |
| `WIKI_PATH_027` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_027} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock VL` | [016-prefill.cmd](content/items/artifacts/016-prefill.cmd) (line 2) |
| `WIKI_PATH_028` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_028}"\,\"torch_profiler_with_stack\":false\}` | [016-prefill.cmd](content/items/artifacts/016-prefill.cmd) (line 2) |
| `WIKI_PATH_031` | `:31300/metrics http://192.0.2.2:31301/metrics --output-artifact-dir ${WIKI_PATH_031} --public-dataset semianalysis_cc_traces_weka_062126` | [022-benchmark_command.txt](content/items/artifacts/022-benchmark_command.txt) (line 1) |
| `WIKI_PATH_032` | `RESULT_DIR=${WIKI_PATH_032}` | [025-runtime.env](content/items/artifacts/025-runtime.env) (line 14) |
| `WIKI_PATH_033` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_033}` | [025-runtime.env](content/items/artifacts/025-runtime.env) (line 16) |
| `WIKI_PATH_034` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_034}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_035})` | [027-arm.sh](content/items/artifacts/027-arm.sh) (line 13) |
| `WIKI_PATH_035` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_034}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_035})` | [027-arm.sh](content/items/artifacts/027-arm.sh) (line 13) |
| `WIKI_PATH_036` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_036}","torch_profiler_with_stack":false}')` | [027-arm.sh](content/items/artifacts/027-arm.sh) (line 14) |
| `WIKI_PATH_037` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_037}","torch_profiler_with_stack":false}')` | [027-arm.sh](content/items/artifacts/027-arm.sh) (line 15) |
| `WIKI_PATH_038` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_038} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 VPD_STEPLOG_DIR=` | [032-decode.cmd](content/items/artifacts/032-decode.cmd) (line 2) |
| `WIKI_PATH_039` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_039}"\,\"torch_profiler_with_stack\":false\}` | [032-decode.cmd](content/items/artifacts/032-decode.cmd) (line 2) |
| `WIKI_PATH_041` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_041} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock VL` | [035-prefill.cmd](content/items/artifacts/035-prefill.cmd) (line 2) |
| `WIKI_PATH_042` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_042}"\,\"torch_profiler_with_stack\":false\}` | [035-prefill.cmd](content/items/artifacts/035-prefill.cmd) (line 2) |
| `WIKI_PATH_044` | `#SBATCH -o ${WIKI_PATH_044}` | [042-run_opt7.sbatch](content/items/artifacts/042-run_opt7.sbatch) (line 12) |
| `WIKI_PATH_045` | `W=${WIKI_PATH_045}` | [042-run_opt7.sbatch](content/items/artifacts/042-run_opt7.sbatch) (line 20) |

## Limitations

R9b successful connectivity intervention; minimal R9 control counters and pre-score gate.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-listen_backlog.c](content/items/artifacts/001-listen_backlog.c)
- [002-gsm8k.jsonl](content/items/artifacts/002-gsm8k.jsonl)
- [003-needle128k.jsonl](content/items/artifacts/003-needle128k.jsonl)
- [004-needle16k.jsonl](content/items/artifacts/004-needle16k.jsonl)
- [005-needle64k.jsonl](content/items/artifacts/005-needle64k.jsonl)
- [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt)
- [008-runtime.env](content/items/artifacts/008-runtime.env)
- [009-arm.sh](content/items/artifacts/009-arm.sh)
- [010-compare.txt](content/items/artifacts/010-compare.txt)
- [011-slow-steps.txt](content/items/artifacts/011-slow-steps.txt)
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
- [022-benchmark_command.txt](content/items/artifacts/022-benchmark_command.txt)
- [023-profile_export_aiperf.json](content/items/artifacts/023-profile_export_aiperf.json)
- [025-runtime.env](content/items/artifacts/025-runtime.env)
- [026-server_metrics_export.csv](content/items/artifacts/026-server_metrics_export.csv)
- [027-arm.sh](content/items/artifacts/027-arm.sh)
- [028-compare.txt](content/items/artifacts/028-compare.txt)
- [029-slow-steps.txt](content/items/artifacts/029-slow-steps.txt)
- [030-steplog.txt](content/items/artifacts/030-steplog.txt)
- [031-arm.sh](content/items/artifacts/031-arm.sh)
- [032-decode.cmd](content/items/artifacts/032-decode.cmd)
- [033-decode.log.gz](content/items/artifacts/033-decode.log.gz)
- [034-host-telemetry.txt.gz](content/items/artifacts/034-host-telemetry.txt.gz)
- [035-prefill.cmd](content/items/artifacts/035-prefill.cmd)
- [036-prefill.log.gz](content/items/artifacts/036-prefill.log.gz)
- [037-smoke-golden.json](content/items/artifacts/037-smoke-golden.json)
- [038-summary.txt](content/items/artifacts/038-summary.txt)
- [039-tcp-counters.txt.gz](content/items/artifacts/039-tcp-counters.txt.gz)
- [040-umbp.txt](content/items/artifacts/040-umbp.txt)
- [041-pipeline9.sh](content/items/artifacts/041-pipeline9.sh)
- [042-run_opt7.sbatch](content/items/artifacts/042-run_opt7.sbatch)
