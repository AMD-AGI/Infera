# DeepSeek-V4.1 Flash vLLM decode stability with profiler registration disabled

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:runtime` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Check whether the segmented decode graph survives the earlier profiling-intercept hang.

## Run and environment

C832 on 1P1D four MI355X; segmented graph executor retained, decode ROCPROFILER_REGISTER_ENABLED=0, e02 also disables prefill registration. The AgentX timing used simulated acceptance 3.26.

Original run identities: `e01-c20-dfix-c832-n01`, `e02-c22-noprof-c832-n01`.

## Results

Original after-fix e01 service completed 654,623 tok/s/GPU; e02 with P registration also disabled completed 658,305 tok/s/GPU, a distinct successful serving observation. Source reports no decode hang through e01–e06b. Use these actual runs as stability confirmation, not the missing standalone ~59k step repro.

Comparison: Successful post-intervention operation; predecessor d05/d06 deadlock failure family described in source diagnosis, not an admitted score.

Validation: Raw e01 GSM8K 197/200, all needles 32/32, final score error_summary empty; e02 export also error_summary empty. Source no deaths/hangs.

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

Compare the retained e01 run, with registration disabled on D, and e02, with registration also disabled on P. Check request errors, score-window completion and the separate e01 needle gates.

The retained commands also switch on the source's runtime overlay modules. Each `.pth` file imports its module when Python starts, and the module patches vLLM only when the command sets its switch (`VPD_*`, `AUX_STREAM_PRIORITY` or `VLLM_UVA_VMM`). The source launcher mounted each `.py` and `.pth` pair into the engine's site-packages. The retained pairs are the source revision's files, committed before these runs and unchanged since; the engine logs name each active module.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, rebuild the recorded engine image with the [shared DSv4.1 vLLM image recipe](../dsv41-original-pd-queue-sweep/content/items/code/README.md), start the deployment from the retained commands with its [launcher](../dsv41-original-pd-queue-sweep/content/items/code/launch_1p1d.sh) and the values the recipe lists for these runs, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [005-benchmark_command.txt](content/items/artifacts/005-benchmark_command.txt)
- [008-runtime.env](content/items/artifacts/008-runtime.env)
- [010-arm.sh](content/items/artifacts/010-arm.sh)
- [017-decode.cmd](content/items/artifacts/017-decode.cmd)
- [020-prefill.cmd](content/items/artifacts/020-prefill.cmd)
- [024-benchmark_command.txt](content/items/artifacts/024-benchmark_command.txt)
- [027-runtime.env](content/items/artifacts/027-runtime.env)
- [029-arm.sh](content/items/artifacts/029-arm.sh)
- [036-decode.cmd](content/items/artifacts/036-decode.cmd)
- [039-prefill.cmd](content/items/artifacts/039-prefill.cmd)
- [dsv41-k39-f05-serving/034-p_moe_chunk2.pth](../dsv41-k39-f05-serving/content/items/artifacts/034-p_moe_chunk2.pth)
- [dsv41-k39-f05-serving/035-p_moe_chunk2.py](../dsv41-k39-f05-serving/content/items/artifacts/035-p_moe_chunk2.py)
- [dsv41-k39-f05-serving/036-p_fp8_combine.pth](../dsv41-k39-f05-serving/content/items/artifacts/036-p_fp8_combine.pth)
- [dsv41-k39-f05-serving/037-p_fp8_combine.py](../dsv41-k39-f05-serving/content/items/artifacts/037-p_fp8_combine.py)
- [dsv41-k39-f05-serving/038-p_fp4_passthrough.pth](../dsv41-k39-f05-serving/content/items/artifacts/038-p_fp4_passthrough.pth)
- [dsv41-k39-f05-serving/039-p_fp4_passthrough.py](../dsv41-k39-f05-serving/content/items/artifacts/039-p_fp4_passthrough.py)
- [dsv41-k39-f05-serving/040-mxfp4_quant_rt.pth](../dsv41-k39-f05-serving/content/items/artifacts/040-mxfp4_quant_rt.pth)
- [dsv41-k39-f05-serving/041-mxfp4_quant_rt.py](../dsv41-k39-f05-serving/content/items/artifacts/041-mxfp4_quant_rt.py)
- [dsv41-decode-workspace-e06b/048-d_fp8_dispatch.pth](../dsv41-decode-workspace-e06b/content/items/artifacts/048-d_fp8_dispatch.pth)
- [dsv41-decode-workspace-e06b/049-d_fp8_dispatch.py](../dsv41-decode-workspace-e06b/content/items/artifacts/049-d_fp8_dispatch.py)
- [dsv41-decode-workspace-e06b/050-fp8_combine_g.pth](../dsv41-decode-workspace-e06b/content/items/artifacts/050-fp8_combine_g.pth)
- [dsv41-vllm-fp8-combine-collective/001-fp8_combine_g.py](../dsv41-vllm-fp8-combine-collective/content/items/artifacts/001-fp8_combine_g.py)
- [dsv41-k39-trace-step-replay/vpd_steplog.pth](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.pth)
- [dsv41-k39-trace-step-replay/vpd_steplog.py](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.py)
- [dsv41-decode-workspace-e06b/054-aux_prio.pth](../dsv41-decode-workspace-e06b/content/items/artifacts/054-aux_prio.pth)
- [dsv41-prefill-shared-expert-aux/002-aux_prio.py](../dsv41-prefill-shared-expert-aux/content/items/artifacts/002-aux_prio.py)
- [dsv41-uva-vmm-r14/001-uva_vmm.pth](../dsv41-uva-vmm-r14/content/items/artifacts/001-uva_vmm.pth)
- [dsv41-uva-vmm-r14/002-uva_vmm.py](../dsv41-uva-vmm-r14/content/items/artifacts/002-uva_vmm.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `${WIKI_PATH_001} profile --url http://192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4` | [005-benchmark_command.txt](content/items/artifacts/005-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `MODEL=${WIKI_PATH_002}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 2) |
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
| `WIKI_PATH_014` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015} VPD_STEPLOG_FLUSH_S=0 VP` | [010-arm.sh](content/items/artifacts/010-arm.sh) (line 22) |
| `WIKI_PATH_015` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [010-arm.sh](content/items/artifacts/010-arm.sh) (line 22) |
| `WIKI_PATH_016` | `MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_016} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${W` | [017-decode.cmd](content/items/artifacts/017-decode.cmd) (line 2) |
| `WIKI_PATH_017` | `6} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_017} ABRT_BT_DIR=${WIKI_PATH_018} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESH` | [017-decode.cmd](content/items/artifacts/017-decode.cmd) (line 2) |
| `WIKI_PATH_018` | `VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_017} ABRT_BT_DIR=${WIKI_PATH_018} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY` | [017-decode.cmd](content/items/artifacts/017-decode.cmd) (line 2) |
| `WIKI_PATH_026` | `MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_026} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock` | [020-prefill.cmd](content/items/artifacts/020-prefill.cmd) (line 2) |
| `WIKI_PATH_028` | `:31300/metrics http://192.0.2.1:31301/metrics --output-artifact-dir ${WIKI_PATH_028} --public-dataset semianalysis_cc_traces_weka_062126` | [024-benchmark_command.txt](content/items/artifacts/024-benchmark_command.txt) (line 1) |
| `WIKI_PATH_029` | `RESULT_DIR=${WIKI_PATH_029}` | [027-runtime.env](content/items/artifacts/027-runtime.env) (line 14) |
| `WIKI_PATH_030` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_030}` | [027-runtime.env](content/items/artifacts/027-runtime.env) (line 16) |
| `WIKI_PATH_031` | `# arm ${WIKI_PATH_031}` | [029-arm.sh](content/items/artifacts/029-arm.sh) (line 1) |
| `WIKI_PATH_032` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_032}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_033} VPD_STEPLOG_FLUSH_S=0 VP` | [029-arm.sh](content/items/artifacts/029-arm.sh) (line 13) |
| `WIKI_PATH_033` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_032}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_033} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [029-arm.sh](content/items/artifacts/029-arm.sh) (line 13) |
| `WIKI_PATH_034` | `MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_034} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${W` | [036-decode.cmd](content/items/artifacts/036-decode.cmd) (line 2) |
| `WIKI_PATH_035` | `4} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_035} ABRT_BT_DIR=${WIKI_PATH_036} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESH` | [036-decode.cmd](content/items/artifacts/036-decode.cmd) (line 2) |
| `WIKI_PATH_036` | `VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_035} ABRT_BT_DIR=${WIKI_PATH_036} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY` | [036-decode.cmd](content/items/artifacts/036-decode.cmd) (line 2) |
| `WIKI_PATH_038` | `MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_038} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock` | [039-prefill.cmd](content/items/artifacts/039-prefill.cmd) (line 2) |

## Limitations

These completed windows corroborate stability only. The original isolated long-step hang reproduction is unavailable.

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
- [010-arm.sh](content/items/artifacts/010-arm.sh)
- [011-compare.txt](content/items/artifacts/011-compare.txt)
- [014-steplog.txt](content/items/artifacts/014-steplog.txt)
- [015-umbp-avail.txt](content/items/artifacts/015-umbp-avail.txt)
- [017-decode.cmd](content/items/artifacts/017-decode.cmd)
- [018-decode.log.gz](content/items/artifacts/018-decode.log.gz)
- [020-prefill.cmd](content/items/artifacts/020-prefill.cmd)
- [021-prefill.log.gz](content/items/artifacts/021-prefill.log.gz)
- [024-benchmark_command.txt](content/items/artifacts/024-benchmark_command.txt)
- [025-profile_export_aiperf.json](content/items/artifacts/025-profile_export_aiperf.json)
- [027-runtime.env](content/items/artifacts/027-runtime.env)
- [029-arm.sh](content/items/artifacts/029-arm.sh)
- [030-compare.txt](content/items/artifacts/030-compare.txt)
- [033-steplog.txt](content/items/artifacts/033-steplog.txt)
- [034-umbp-avail.txt](content/items/artifacts/034-umbp-avail.txt)
- [036-decode.cmd](content/items/artifacts/036-decode.cmd)
- [037-decode.log.gz](content/items/artifacts/037-decode.log.gz)
- [039-prefill.cmd](content/items/artifacts/039-prefill.cmd)
- [040-prefill.log.gz](content/items/artifacts/040-prefill.log.gz)
- [043-LOG.md](content/items/artifacts/043-LOG.md)
- [044-decode-deadlock.md](content/items/artifacts/044-decode-deadlock.md)
- [dsv41-k39-f05-serving/034-p_moe_chunk2.pth](../dsv41-k39-f05-serving/content/items/artifacts/034-p_moe_chunk2.pth)
- [dsv41-k39-f05-serving/035-p_moe_chunk2.py](../dsv41-k39-f05-serving/content/items/artifacts/035-p_moe_chunk2.py)
- [dsv41-k39-f05-serving/036-p_fp8_combine.pth](../dsv41-k39-f05-serving/content/items/artifacts/036-p_fp8_combine.pth)
- [dsv41-k39-f05-serving/037-p_fp8_combine.py](../dsv41-k39-f05-serving/content/items/artifacts/037-p_fp8_combine.py)
- [dsv41-k39-f05-serving/038-p_fp4_passthrough.pth](../dsv41-k39-f05-serving/content/items/artifacts/038-p_fp4_passthrough.pth)
- [dsv41-k39-f05-serving/039-p_fp4_passthrough.py](../dsv41-k39-f05-serving/content/items/artifacts/039-p_fp4_passthrough.py)
- [dsv41-k39-f05-serving/040-mxfp4_quant_rt.pth](../dsv41-k39-f05-serving/content/items/artifacts/040-mxfp4_quant_rt.pth)
- [dsv41-k39-f05-serving/041-mxfp4_quant_rt.py](../dsv41-k39-f05-serving/content/items/artifacts/041-mxfp4_quant_rt.py)
- [dsv41-decode-workspace-e06b/048-d_fp8_dispatch.pth](../dsv41-decode-workspace-e06b/content/items/artifacts/048-d_fp8_dispatch.pth)
- [dsv41-decode-workspace-e06b/049-d_fp8_dispatch.py](../dsv41-decode-workspace-e06b/content/items/artifacts/049-d_fp8_dispatch.py)
- [dsv41-decode-workspace-e06b/050-fp8_combine_g.pth](../dsv41-decode-workspace-e06b/content/items/artifacts/050-fp8_combine_g.pth)
- [dsv41-vllm-fp8-combine-collective/001-fp8_combine_g.py](../dsv41-vllm-fp8-combine-collective/content/items/artifacts/001-fp8_combine_g.py)
- [dsv41-k39-trace-step-replay/vpd_steplog.pth](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.pth)
- [dsv41-k39-trace-step-replay/vpd_steplog.py](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.py)
- [dsv41-decode-workspace-e06b/054-aux_prio.pth](../dsv41-decode-workspace-e06b/content/items/artifacts/054-aux_prio.pth)
- [dsv41-prefill-shared-expert-aux/002-aux_prio.py](../dsv41-prefill-shared-expert-aux/content/items/artifacts/002-aux_prio.py)
- [dsv41-uva-vmm-r14/001-uva_vmm.pth](../dsv41-uva-vmm-r14/content/items/artifacts/001-uva_vmm.pth)
- [dsv41-uva-vmm-r14/002-uva_vmm.py](../dsv41-uva-vmm-r14/content/items/artifacts/002-uva_vmm.py)
