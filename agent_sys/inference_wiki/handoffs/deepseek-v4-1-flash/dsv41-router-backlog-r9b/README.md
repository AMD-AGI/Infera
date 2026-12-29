# DeepSeek-V4.1 Flash vLLM listener backlog and warmup connection resets

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:runtime` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:router` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Check for listener overflow at the warmup phase transition.

## Run and environment

DeepSeek-V4.1 Flash vLLM on MI355X. R9 and R9b used the C640 r4-hipvmm configuration with a listener-backlog change. The AgentX timing used simulated acceptance 3.51.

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

Compare R9 and R9b at C640. Verify the effective listener backlog of 4,096 and sample ListenOverflows, ListenDrops and SyncookiesFailed across the burst. Reconcile counters with client resets.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher. Supply the allocation, working directory, partition, account, QoS and output path at submission. Replace placeholders before submitting the batch file.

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

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `${WIKI_PATH_001} profile --url http://192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4` | [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `MODEL=${WIKI_PATH_002}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 2) |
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
| `WIKI_PATH_018` | `File "${WIKI_PATH_018}", line 107, in <module>` | [010-compare.txt](content/items/artifacts/010-compare.txt) (line 2) |
| `WIKI_PATH_019` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_019} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 VPD_STEPLOG_DI` | [013-decode.cmd](content/items/artifacts/013-decode.cmd) (line 2) |
| `WIKI_PATH_020` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_020}"\,\"torch_profiler_with_stack\":false\}` | [013-decode.cmd](content/items/artifacts/013-decode.cmd) (line 2) |
| `WIKI_PATH_027` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_027} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock` | [016-prefill.cmd](content/items/artifacts/016-prefill.cmd) (line 2) |
| `WIKI_PATH_028` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_028}"\,\"torch_profiler_with_stack\":false\}` | [016-prefill.cmd](content/items/artifacts/016-prefill.cmd) (line 2) |
| `WIKI_PATH_031` | `:31300/metrics http://192.0.2.2:31301/metrics --output-artifact-dir ${WIKI_PATH_031} --public-dataset semianalysis_cc_traces_weka_062126` | [022-benchmark_command.txt](content/items/artifacts/022-benchmark_command.txt) (line 1) |
| `WIKI_PATH_032` | `RESULT_DIR=${WIKI_PATH_032}` | [025-runtime.env](content/items/artifacts/025-runtime.env) (line 14) |
| `WIKI_PATH_033` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_033}` | [025-runtime.env](content/items/artifacts/025-runtime.env) (line 16) |
| `WIKI_PATH_034` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_034}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_035})` | [027-arm.sh](content/items/artifacts/027-arm.sh) (line 13) |
| `WIKI_PATH_035` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_034}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_035})` | [027-arm.sh](content/items/artifacts/027-arm.sh) (line 13) |
| `WIKI_PATH_036` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_036}","torch_profiler_with_stack":false}')` | [027-arm.sh](content/items/artifacts/027-arm.sh) (line 14) |
| `WIKI_PATH_037` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_037}","torch_profiler_with_stack":false}')` | [027-arm.sh](content/items/artifacts/027-arm.sh) (line 15) |
| `WIKI_PATH_038` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_038} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 VPD_STEPLOG_DI` | [032-decode.cmd](content/items/artifacts/032-decode.cmd) (line 2) |
| `WIKI_PATH_039` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_039}"\,\"torch_profiler_with_stack\":false\}` | [032-decode.cmd](content/items/artifacts/032-decode.cmd) (line 2) |
| `WIKI_PATH_041` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_041} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock` | [035-prefill.cmd](content/items/artifacts/035-prefill.cmd) (line 2) |
| `WIKI_PATH_042` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_042}"\,\"torch_profiler_with_stack\":false\}` | [035-prefill.cmd](content/items/artifacts/035-prefill.cmd) (line 2) |
| `WIKI_PATH_045` | `W=${WIKI_PATH_045}` | [042-run_opt7.sbatch](content/items/artifacts/042-run_opt7.sbatch) (line 20) |

## Limitations

The two nodes differed. The repeated arm reused the R9 quality gate. Its zero-error warmup qualifies the connection path.

Step recorder: VPD_STEPLOG_DIR loaded instr/vpd_steplog.py. The pinned revision's version, which adds VPD_STEPLOG_FLUSH_S and VPD_STEPLOG_BEGIN, was committed on 2026-11-25, after these runs. The version committed before them is 301c5686ae6b5e6b0724aed2692e548690ba819c:contributor/vllm-1p1d-dsv41-cluster-a-20261123/instr/vpd_steplog.py:441f98863f2f050b7d91697d807e0a0893c7070e80aafc41407e99da6d30febf, loaded by 0462ce11e53aa923bf0ff7bae19e6c140f1f1f34:contributor/vllm-1p1d-dsv41-cluster-a-20261123/instr/vpd_steplog.pth:e061f0eb5f39dad0cd72d6d76809ecc637a5073afa9954a738326f2a8a517343.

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
