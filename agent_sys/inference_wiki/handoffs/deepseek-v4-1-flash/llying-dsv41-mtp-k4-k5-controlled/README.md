# DeepSeek-V4.1 Flash mtp k4 k5 controlled

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:kernel` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `method:mtp` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original deepseek-v4-1-flash experiment collection by llying.

## Run and environment

DSv4.1 Flash, vLLM, MI355X. Preserve the original workload, graph/MTP mode, stage and measurement boundary.

Original run identities: `d04-c17-k4-c832-n04`, `d05-c15-p4pass-c832-n04-r2`.

## Results

Same-node C832 k=4 vs k=5: 626,934 vs 599,242 (+4.6%); D decode slope .258 vs .304 ms/request, cadence 84.9 vs 98.0 ms, interactivity 33.0 vs 31.1. k=4 golden acceptance 3.26 vs k=5 3.51.

Comparison: d04 k4 then warm d05 k5 re-run (first d05 warmup deadlocked). Both P slow relative to typical but comparable on same node.

Validation: d04 raw GSM8K 195/200; needle16k,64k,128k each 32/32 and source gate verified. d05 GATE=0 uses prior c15 validated gate (d03 GSM8K 196/200, each needle 32/32). Both final JSON exports error_summary empty. Simulated acceptance is a historical measurement contract.

### Retained output and validation examples

- [002-gsm8k.jsonl](content/items/artifacts/002-gsm8k.jsonl)
- [003-needle128k.jsonl](content/items/artifacts/003-needle128k.jsonl)
- [004-needle16k.jsonl](content/items/artifacts/004-needle16k.jsonl)
- [005-needle64k.jsonl](content/items/artifacts/005-needle64k.jsonl)
- [008-gsm8k.jsonl](content/items/artifacts/008-gsm8k.jsonl)
- [009-needle128k.jsonl](content/items/artifacts/009-needle128k.jsonl)
- [010-needle16k.jsonl](content/items/artifacts/010-needle16k.jsonl)
- [011-needle64k.jsonl](content/items/artifacts/011-needle64k.jsonl)
- [018-compare.txt](content/items/artifacts/018-compare.txt)
- [021-steplog.txt](content/items/artifacts/021-steplog.txt)
- [037-compare.txt](content/items/artifacts/037-compare.txt)
- [040-steplog.txt](content/items/artifacts/040-steplog.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-c17-k4.sh](content/items/artifacts/001-c17-k4.sh)
- [012-benchmark_command.txt](content/items/artifacts/012-benchmark_command.txt)
- [015-runtime.env](content/items/artifacts/015-runtime.env)
- [017-arm.sh](content/items/artifacts/017-arm.sh)
- [023-arm.sh](content/items/artifacts/023-arm.sh)
- [024-decode.cmd](content/items/artifacts/024-decode.cmd)
- [027-prefill.cmd](content/items/artifacts/027-prefill.cmd)
- [031-benchmark_command.txt](content/items/artifacts/031-benchmark_command.txt)
- [034-runtime.env](content/items/artifacts/034-runtime.env)
- [036-arm.sh](content/items/artifacts/036-arm.sh)
- [042-arm.sh](content/items/artifacts/042-arm.sh)
- [043-decode.cmd](content/items/artifacts/043-decode.cmd)
- [046-prefill.cmd](content/items/artifacts/046-prefill.cmd)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `source ${WIKI_PATH_001}` | [001-c17-k4.sh](content/items/artifacts/001-c17-k4.sh) (line 7) |
| `WIKI_PATH_002` | `192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer ${WIKI_PATH_002} --concurrency 832 --benchmark-duration 3600 --failed-request-threshold` | [012-benchmark_command.txt](content/items/artifacts/012-benchmark_command.txt) (line 1) |
| `WIKI_PATH_016` | `${WIKI_PATH_016} profile --url http://192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer ${WIKI_PATH_002} --concurrency 832 --benchmark-du` | [012-benchmark_command.txt](content/items/artifacts/012-benchmark_command.txt) (line 1) |
| `WIKI_PATH_017` | `:31300/metrics http://192.0.2.1:31301/metrics --output-artifact-dir ${WIKI_PATH_017} --public-dataset semianalysis_cc_traces_weka_062126` | [012-benchmark_command.txt](content/items/artifacts/012-benchmark_command.txt) (line 1) |
| `WIKI_PATH_018` | `INFMAX_CONTAINER_WORKSPACE=${WIKI_PATH_018}` | [015-runtime.env](content/items/artifacts/015-runtime.env) (line 1) |
| `WIKI_PATH_019` | `RESULT_DIR=${WIKI_PATH_019}` | [015-runtime.env](content/items/artifacts/015-runtime.env) (line 14) |
| `WIKI_PATH_020` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_020}` | [015-runtime.env](content/items/artifacts/015-runtime.env) (line 16) |
| `WIKI_PATH_021` | `AIPERF_RUNTIME_DIR=${WIKI_PATH_021}` | [015-runtime.env](content/items/artifacts/015-runtime.env) (line 54) |
| `WIKI_PATH_022` | `HF_HOME=${WIKI_PATH_022}` | [015-runtime.env](content/items/artifacts/015-runtime.env) (line 55) |
| `WIKI_PATH_023` | `HF_HUB_CACHE=${WIKI_PATH_023}` | [015-runtime.env](content/items/artifacts/015-runtime.env) (line 56) |
| `WIKI_PATH_024` | `MPLCONFIGDIR=${WIKI_PATH_024}` | [015-runtime.env](content/items/artifacts/015-runtime.env) (line 57) |
| `WIKI_PATH_025` | `XDG_CACHE_HOME=${WIKI_PATH_025}` | [015-runtime.env](content/items/artifacts/015-runtime.env) (line 58) |
| `WIKI_PATH_026` | `# arm ${WIKI_PATH_026}` | [017-arm.sh](content/items/artifacts/017-arm.sh) (line 1) |
| `WIKI_PATH_027` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_027}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_028} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [017-arm.sh](content/items/artifacts/017-arm.sh) (line 14) |
| `WIKI_PATH_028` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_027}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_028} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [017-arm.sh](content/items/artifacts/017-arm.sh) (line 14) |
| `WIKI_PATH_029` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_029}","torch_profiler_with_stack":false}')` | [017-arm.sh](content/items/artifacts/017-arm.sh) (line 15) |
| `WIKI_PATH_030` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_030}","torch_profiler_with_stack":false}')` | [017-arm.sh](content/items/artifacts/017-arm.sh) (line 16) |
| `WIKI_PATH_031` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_031} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=/usr/` | [024-decode.cmd](content/items/artifacts/024-decode.cmd) (line 2) |
| `WIKI_PATH_032` | `ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=/usr/local/lib/libhip_gem_alloc.so:${WIKI_PATH_032} ABRT_BT_DIR=${WIKI_PATH_033} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOL` | [024-decode.cmd](content/items/artifacts/024-decode.cmd) (line 2) |
| `WIKI_PATH_033` | `OAD=/usr/local/lib/libhip_gem_alloc.so:${WIKI_PATH_032} ABRT_BT_DIR=${WIKI_PATH_033} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY=1` | [024-decode.cmd](content/items/artifacts/024-decode.cmd) (line 2) |
| `WIKI_PATH_034` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_034}"\,\"torch_profiler_with_stack\":false\}` | [024-decode.cmd](content/items/artifacts/024-decode.cmd) (line 2) |
| `WIKI_PATH_037` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_037} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock VL` | [027-prefill.cmd](content/items/artifacts/027-prefill.cmd) (line 2) |
| `WIKI_PATH_038` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_038}"\,\"torch_profiler_with_stack\":false\}` | [027-prefill.cmd](content/items/artifacts/027-prefill.cmd) (line 2) |
| `WIKI_PATH_040` | `:31300/metrics http://192.0.2.1:31301/metrics --output-artifact-dir ${WIKI_PATH_040} --public-dataset semianalysis_cc_traces_weka_062126` | [031-benchmark_command.txt](content/items/artifacts/031-benchmark_command.txt) (line 1) |
| `WIKI_PATH_041` | `RESULT_DIR=${WIKI_PATH_041}` | [034-runtime.env](content/items/artifacts/034-runtime.env) (line 14) |
| `WIKI_PATH_042` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_042}` | [034-runtime.env](content/items/artifacts/034-runtime.env) (line 16) |
| `WIKI_PATH_043` | `source ${WIKI_PATH_043}` | [036-arm.sh](content/items/artifacts/036-arm.sh) (line 10) |
| `WIKI_PATH_044` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_044}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_045} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [036-arm.sh](content/items/artifacts/036-arm.sh) (line 17) |
| `WIKI_PATH_045` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_044}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_045} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [036-arm.sh](content/items/artifacts/036-arm.sh) (line 17) |
| `WIKI_PATH_046` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_046}","torch_profiler_with_stack":false}')` | [036-arm.sh](content/items/artifacts/036-arm.sh) (line 18) |
| `WIKI_PATH_047` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_047}","torch_profiler_with_stack":false}')` | [036-arm.sh](content/items/artifacts/036-arm.sh) (line 19) |
| `WIKI_PATH_048` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_048} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=/usr/` | [043-decode.cmd](content/items/artifacts/043-decode.cmd) (line 2) |
| `WIKI_PATH_049` | `ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=/usr/local/lib/libhip_gem_alloc.so:${WIKI_PATH_049} ABRT_BT_DIR=${WIKI_PATH_050} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOL` | [043-decode.cmd](content/items/artifacts/043-decode.cmd) (line 2) |
| `WIKI_PATH_050` | `OAD=/usr/local/lib/libhip_gem_alloc.so:${WIKI_PATH_049} ABRT_BT_DIR=${WIKI_PATH_050} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY=1` | [043-decode.cmd](content/items/artifacts/043-decode.cmd) (line 2) |
| `WIKI_PATH_051` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_051}"\,\"torch_profiler_with_stack\":false\}` | [043-decode.cmd](content/items/artifacts/043-decode.cmd) (line 2) |
| `WIKI_PATH_053` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_053} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock VL` | [046-prefill.cmd](content/items/artifacts/046-prefill.cmd) (line 2) |
| `WIKI_PATH_054` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_054}"\,\"torch_profiler_with_stack\":false\}` | [046-prefill.cmd](content/items/artifacts/046-prefill.cmd) (line 2) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-c17-k4.sh](content/items/artifacts/001-c17-k4.sh)
- [002-gsm8k.jsonl](content/items/artifacts/002-gsm8k.jsonl)
- [003-needle128k.jsonl](content/items/artifacts/003-needle128k.jsonl)
- [004-needle16k.jsonl](content/items/artifacts/004-needle16k.jsonl)
- [005-needle64k.jsonl](content/items/artifacts/005-needle64k.jsonl)
- [006-decode.log.gz](content/items/artifacts/006-decode.log.gz)
- [007-prefill.log.gz](content/items/artifacts/007-prefill.log.gz)
- [008-gsm8k.jsonl](content/items/artifacts/008-gsm8k.jsonl)
- [009-needle128k.jsonl](content/items/artifacts/009-needle128k.jsonl)
- [010-needle16k.jsonl](content/items/artifacts/010-needle16k.jsonl)
- [011-needle64k.jsonl](content/items/artifacts/011-needle64k.jsonl)
- [012-benchmark_command.txt](content/items/artifacts/012-benchmark_command.txt)
- [013-profile_export_aiperf.json](content/items/artifacts/013-profile_export_aiperf.json)
- [015-runtime.env](content/items/artifacts/015-runtime.env)
- [016-server_metrics_export.csv](content/items/artifacts/016-server_metrics_export.csv)
- [017-arm.sh](content/items/artifacts/017-arm.sh)
- [018-compare.txt](content/items/artifacts/018-compare.txt)
- [019-kfd-evictions.txt](content/items/artifacts/019-kfd-evictions.txt)
- [020-slow-steps.txt](content/items/artifacts/020-slow-steps.txt)
- [021-steplog.txt](content/items/artifacts/021-steplog.txt)
- [022-umbp-avail.txt](content/items/artifacts/022-umbp-avail.txt)
- [023-arm.sh](content/items/artifacts/023-arm.sh)
- [024-decode.cmd](content/items/artifacts/024-decode.cmd)
- [025-decode.log.gz](content/items/artifacts/025-decode.log.gz)
- [026-host-telemetry.txt.gz](content/items/artifacts/026-host-telemetry.txt.gz)
- [027-prefill.cmd](content/items/artifacts/027-prefill.cmd)
- [028-prefill.log.gz](content/items/artifacts/028-prefill.log.gz)
- [029-smoke-golden.json](content/items/artifacts/029-smoke-golden.json)
- [030-tcp-counters.txt.gz](content/items/artifacts/030-tcp-counters.txt.gz)
- [031-benchmark_command.txt](content/items/artifacts/031-benchmark_command.txt)
- [032-profile_export_aiperf.json](content/items/artifacts/032-profile_export_aiperf.json)
- [034-runtime.env](content/items/artifacts/034-runtime.env)
- [035-server_metrics_export.csv](content/items/artifacts/035-server_metrics_export.csv)
- [036-arm.sh](content/items/artifacts/036-arm.sh)
- [037-compare.txt](content/items/artifacts/037-compare.txt)
- [038-kfd-evictions.txt](content/items/artifacts/038-kfd-evictions.txt)
- [039-slow-steps.txt](content/items/artifacts/039-slow-steps.txt)
- [040-steplog.txt](content/items/artifacts/040-steplog.txt)
- [041-umbp-avail.txt](content/items/artifacts/041-umbp-avail.txt)
- [042-arm.sh](content/items/artifacts/042-arm.sh)
- [043-decode.cmd](content/items/artifacts/043-decode.cmd)
- [044-decode.log.gz](content/items/artifacts/044-decode.log.gz)
- [045-host-telemetry.txt.gz](content/items/artifacts/045-host-telemetry.txt.gz)
- [046-prefill.cmd](content/items/artifacts/046-prefill.cmd)
- [047-prefill.log.gz](content/items/artifacts/047-prefill.log.gz)
- [048-smoke-golden.json](content/items/artifacts/048-smoke-golden.json)
- [049-tcp-counters.txt.gz](content/items/artifacts/049-tcp-counters.txt.gz)
