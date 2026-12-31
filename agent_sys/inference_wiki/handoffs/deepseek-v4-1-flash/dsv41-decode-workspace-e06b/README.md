# DeepSeek-V4.1 Flash vLLM decode workspace cap and usable KV capacity

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:capacity` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Recover usable decode KV capacity by bounding the workspace.

## Run and environment

DeepSeek-V4.1 Flash vLLM on MI355X, C896 e05 and e06b. The decode workspace cap changes between these deployments. The AgentX timing used simulated acceptance 3.26.

Original run identities: `e05-c22-c896-n01`, `e06b-c30-dmnbt-c896-n10`.

## Results

Decode max-num-batched-tokens 4096 increased usable D KV memory 87.57 -> 96.47 GiB (+10.2%). At nearly equal D running requests (303.6/302.8 vs 301.5/300.9 per rank), D KV usage fell from mean 0.818/0.806 to 0.730/0.736 and p90 0.976/0.959 to 0.868/0.870. vLLM's reported KV tokens per rank, 42.98M -> 63.09M (+47%), are not a byte measure, and the source left them unverified. e06b 685,292 vs e05 674,919 cross-node reference only.

Comparison: e05 before vs e06b after on different nodes, comparable config except D workspace cap/priming state; capacity observation at startup is the admitted boundary.

Validation: Prior post-fix c22 gate context; e06b completed rc=0 and no deadlock; both exports contain InvalidInferenceResultError entries, so no isolated throughput/quality claim. Keep real metric/quality boundary.

### Retained output and validation examples

- [008-compare.txt](content/items/artifacts/008-compare.txt)
- [011-steplog.txt](content/items/artifacts/011-steplog.txt)
- [027-compare.txt](content/items/artifacts/027-compare.txt)
- [030-steplog.txt](content/items/artifacts/030-steplog.txt)

## Reproduction

Compare e05 and e06b at C896. Check the effective D token cap of 4,096, read startup KV GiB on each rank, then compare the D KV p90 over the measured windows.

The retained commands also switch on the source's runtime overlay modules. Each `.pth` file imports its module when Python starts, and the module patches vLLM only when the command sets its switch (`VPD_*`, `AUX_STREAM_PRIORITY` or `VLLM_UVA_VMM`). The source launcher mounted each `.py` and `.pth` pair into the engine's site-packages. The retained pairs are the source revision's files, committed before these runs and unchanged since; the engine logs name each active module.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, rebuild the recorded engine image with the [shared DSv4.1 vLLM image recipe](../dsv41-original-pd-queue-sweep/content/items/code/README.md), start the deployment from the retained commands with its [launcher](../dsv41-original-pd-queue-sweep/content/items/code/launch_1p1d.sh) and the values the recipe lists for these runs, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-c30-dmnbt-np.sh](content/items/artifacts/001-c30-dmnbt-np.sh)
- [002-benchmark_command.txt](content/items/artifacts/002-benchmark_command.txt)
- [005-runtime.env](content/items/artifacts/005-runtime.env)
- [007-arm.sh](content/items/artifacts/007-arm.sh)
- [014-decode.cmd](content/items/artifacts/014-decode.cmd)
- [017-prefill.cmd](content/items/artifacts/017-prefill.cmd)
- [021-benchmark_command.txt](content/items/artifacts/021-benchmark_command.txt)
- [024-runtime.env](content/items/artifacts/024-runtime.env)
- [026-arm.sh](content/items/artifacts/026-arm.sh)
- [033-decode.cmd](content/items/artifacts/033-decode.cmd)
- [036-prefill.cmd](content/items/artifacts/036-prefill.cmd)
- [dsv41-k39-f05-serving/034-p_moe_chunk2.pth](../dsv41-k39-f05-serving/content/items/artifacts/034-p_moe_chunk2.pth)
- [dsv41-k39-f05-serving/035-p_moe_chunk2.py](../dsv41-k39-f05-serving/content/items/artifacts/035-p_moe_chunk2.py)
- [dsv41-k39-f05-serving/036-p_fp8_combine.pth](../dsv41-k39-f05-serving/content/items/artifacts/036-p_fp8_combine.pth)
- [dsv41-k39-f05-serving/037-p_fp8_combine.py](../dsv41-k39-f05-serving/content/items/artifacts/037-p_fp8_combine.py)
- [dsv41-k39-f05-serving/038-p_fp4_passthrough.pth](../dsv41-k39-f05-serving/content/items/artifacts/038-p_fp4_passthrough.pth)
- [dsv41-k39-f05-serving/039-p_fp4_passthrough.py](../dsv41-k39-f05-serving/content/items/artifacts/039-p_fp4_passthrough.py)
- [dsv41-k39-f05-serving/040-mxfp4_quant_rt.pth](../dsv41-k39-f05-serving/content/items/artifacts/040-mxfp4_quant_rt.pth)
- [dsv41-k39-f05-serving/041-mxfp4_quant_rt.py](../dsv41-k39-f05-serving/content/items/artifacts/041-mxfp4_quant_rt.py)
- [048-d_fp8_dispatch.pth](content/items/artifacts/048-d_fp8_dispatch.pth)
- [049-d_fp8_dispatch.py](content/items/artifacts/049-d_fp8_dispatch.py)
- [050-fp8_combine_g.pth](content/items/artifacts/050-fp8_combine_g.pth)
- [dsv41-vllm-fp8-combine-collective/001-fp8_combine_g.py](../dsv41-vllm-fp8-combine-collective/content/items/artifacts/001-fp8_combine_g.py)
- [dsv41-k39-trace-step-replay/vpd_steplog.pth](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.pth)
- [dsv41-k39-trace-step-replay/vpd_steplog.py](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.py)
- [054-aux_prio.pth](content/items/artifacts/054-aux_prio.pth)
- [dsv41-prefill-shared-expert-aux/002-aux_prio.py](../dsv41-prefill-shared-expert-aux/content/items/artifacts/002-aux_prio.py)
- [dsv41-uva-vmm-r14/001-uva_vmm.pth](../dsv41-uva-vmm-r14/content/items/artifacts/001-uva_vmm.pth)
- [dsv41-uva-vmm-r14/002-uva_vmm.py](../dsv41-uva-vmm-r14/content/items/artifacts/002-uva_vmm.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `source ${WIKI_PATH_001}` | [001-c30-dmnbt-np.sh](content/items/artifacts/001-c30-dmnbt-np.sh) (line 4) |
| `WIKI_PATH_002` | `${WIKI_PATH_002} profile --url http://192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4` | [002-benchmark_command.txt](content/items/artifacts/002-benchmark_command.txt) (line 1) |
| `WIKI_PATH_003` | `MODEL=${WIKI_PATH_003}` | [005-runtime.env](content/items/artifacts/005-runtime.env) (line 2) |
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
| `WIKI_PATH_014` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015} VPD_STEPLOG_FLUSH_S=0 VP` | [007-arm.sh](content/items/artifacts/007-arm.sh) (line 13) |
| `WIKI_PATH_015` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [007-arm.sh](content/items/artifacts/007-arm.sh) (line 13) |
| `WIKI_PATH_016` | `MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_016} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${W` | [014-decode.cmd](content/items/artifacts/014-decode.cmd) (line 2) |
| `WIKI_PATH_017` | `6} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_017} ABRT_BT_DIR=${WIKI_PATH_018} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESH` | [014-decode.cmd](content/items/artifacts/014-decode.cmd) (line 2) |
| `WIKI_PATH_018` | `VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_017} ABRT_BT_DIR=${WIKI_PATH_018} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY` | [014-decode.cmd](content/items/artifacts/014-decode.cmd) (line 2) |
| `WIKI_PATH_025` | `MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_025} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock` | [017-prefill.cmd](content/items/artifacts/017-prefill.cmd) (line 2) |
| `WIKI_PATH_027` | `:31300/metrics http://192.0.2.2:31301/metrics --output-artifact-dir ${WIKI_PATH_027} --public-dataset semianalysis_cc_traces_weka_062126` | [021-benchmark_command.txt](content/items/artifacts/021-benchmark_command.txt) (line 1) |
| `WIKI_PATH_028` | `RESULT_DIR=${WIKI_PATH_028}` | [024-runtime.env](content/items/artifacts/024-runtime.env) (line 14) |
| `WIKI_PATH_029` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_029}` | [024-runtime.env](content/items/artifacts/024-runtime.env) (line 16) |
| `WIKI_PATH_030` | `# arm ${WIKI_PATH_030}` | [026-arm.sh](content/items/artifacts/026-arm.sh) (line 1) |
| `WIKI_PATH_031` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_031}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_032} VPD_STEPLOG_FLUSH_S=0 VP` | [026-arm.sh](content/items/artifacts/026-arm.sh) (line 11) |
| `WIKI_PATH_032` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_031}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_032} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [026-arm.sh](content/items/artifacts/026-arm.sh) (line 11) |
| `WIKI_PATH_033` | `MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_033} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${W` | [033-decode.cmd](content/items/artifacts/033-decode.cmd) (line 2) |
| `WIKI_PATH_034` | `3} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_034} ABRT_BT_DIR=${WIKI_PATH_035} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESH` | [033-decode.cmd](content/items/artifacts/033-decode.cmd) (line 2) |
| `WIKI_PATH_035` | `VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_034} ABRT_BT_DIR=${WIKI_PATH_035} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY` | [033-decode.cmd](content/items/artifacts/033-decode.cmd) (line 2) |
| `WIKI_PATH_038` | `MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_038} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock` | [036-prefill.cmd](content/items/artifacts/036-prefill.cmd) (line 2) |

## Limitations

The arms differ in placement and priming. Bytes per reported KV token tracked --max-num-batched-tokens: 2,187.6 at 16384 (e05 D) and 1,641.7 at 4096 (e06b D), and the d03 and f05 prefill logs give 2,187.8 at 16384 and 2,915.8 at 32768. The +47% token figure is therefore not comparable across the two settings; compare usable bytes and KV usage at equal load instead. Both scores contain invalid requests.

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
- [011-steplog.txt](content/items/artifacts/011-steplog.txt)
- [014-decode.cmd](content/items/artifacts/014-decode.cmd)
- [015-decode.log.gz](content/items/artifacts/015-decode.log.gz)
- [017-prefill.cmd](content/items/artifacts/017-prefill.cmd)
- [018-prefill.log.gz](content/items/artifacts/018-prefill.log.gz)
- [021-benchmark_command.txt](content/items/artifacts/021-benchmark_command.txt)
- [022-profile_export_aiperf.json](content/items/artifacts/022-profile_export_aiperf.json)
- [024-runtime.env](content/items/artifacts/024-runtime.env)
- [025-server_metrics_export.csv](content/items/artifacts/025-server_metrics_export.csv)
- [026-arm.sh](content/items/artifacts/026-arm.sh)
- [027-compare.txt](content/items/artifacts/027-compare.txt)
- [030-steplog.txt](content/items/artifacts/030-steplog.txt)
- [033-decode.cmd](content/items/artifacts/033-decode.cmd)
- [034-decode.log.gz](content/items/artifacts/034-decode.log.gz)
- [036-prefill.cmd](content/items/artifacts/036-prefill.cmd)
- [037-prefill.log.gz](content/items/artifacts/037-prefill.log.gz)
- [dsv41-k39-f05-serving/034-p_moe_chunk2.pth](../dsv41-k39-f05-serving/content/items/artifacts/034-p_moe_chunk2.pth)
- [dsv41-k39-f05-serving/035-p_moe_chunk2.py](../dsv41-k39-f05-serving/content/items/artifacts/035-p_moe_chunk2.py)
- [dsv41-k39-f05-serving/036-p_fp8_combine.pth](../dsv41-k39-f05-serving/content/items/artifacts/036-p_fp8_combine.pth)
- [dsv41-k39-f05-serving/037-p_fp8_combine.py](../dsv41-k39-f05-serving/content/items/artifacts/037-p_fp8_combine.py)
- [dsv41-k39-f05-serving/038-p_fp4_passthrough.pth](../dsv41-k39-f05-serving/content/items/artifacts/038-p_fp4_passthrough.pth)
- [dsv41-k39-f05-serving/039-p_fp4_passthrough.py](../dsv41-k39-f05-serving/content/items/artifacts/039-p_fp4_passthrough.py)
- [dsv41-k39-f05-serving/040-mxfp4_quant_rt.pth](../dsv41-k39-f05-serving/content/items/artifacts/040-mxfp4_quant_rt.pth)
- [dsv41-k39-f05-serving/041-mxfp4_quant_rt.py](../dsv41-k39-f05-serving/content/items/artifacts/041-mxfp4_quant_rt.py)
- [048-d_fp8_dispatch.pth](content/items/artifacts/048-d_fp8_dispatch.pth)
- [049-d_fp8_dispatch.py](content/items/artifacts/049-d_fp8_dispatch.py)
- [050-fp8_combine_g.pth](content/items/artifacts/050-fp8_combine_g.pth)
- [dsv41-vllm-fp8-combine-collective/001-fp8_combine_g.py](../dsv41-vllm-fp8-combine-collective/content/items/artifacts/001-fp8_combine_g.py)
- [dsv41-k39-trace-step-replay/vpd_steplog.pth](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.pth)
- [dsv41-k39-trace-step-replay/vpd_steplog.py](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.py)
- [054-aux_prio.pth](content/items/artifacts/054-aux_prio.pth)
- [dsv41-prefill-shared-expert-aux/002-aux_prio.py](../dsv41-prefill-shared-expert-aux/content/items/artifacts/002-aux_prio.py)
- [dsv41-uva-vmm-r14/001-uva_vmm.pth](../dsv41-uva-vmm-r14/content/items/artifacts/001-uva_vmm.pth)
- [dsv41-uva-vmm-r14/002-uva_vmm.py](../dsv41-uva-vmm-r14/content/items/artifacts/002-uva_vmm.py)
