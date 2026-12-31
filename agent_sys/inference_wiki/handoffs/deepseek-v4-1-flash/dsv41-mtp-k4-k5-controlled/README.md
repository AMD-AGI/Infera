# DeepSeek-V4.1 Flash vLLM same-node MTP draft length 4 versus 5

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:kernel` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:mtp` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Compare draft lengths four and five at the same offered load.

## Run and environment

DeepSeek-V4.1 Flash vLLM on MI355X, C832. The d04 and d05-r2 arms used the same node and different draft lengths.

Original run identities: `d04-c17-k4-c832-n04`, `d05-c15-p4pass-c832-n04-r2`.

## Results

Same-node C832 k=4 vs k=5: 626,934 vs 599,242 (+4.6%); D decode slope .258 vs .304 ms/request, cadence 84.9 vs 98.0 ms, interactivity 33.0 vs 31.1. k=4 golden acceptance 3.26 vs k=5 3.51.

Comparison: d04 k4 then warm d05 k5 re-run (first d05 warmup deadlocked). Both P slow relative to typical but comparable on same node.

Validation: d04 raw GSM8K 195/200; needle 16k,64k,128k each 32/32 and source gate verified. d05 GATE=0 uses prior c15 validated gate (d03 GSM8K 196/200, each needle 32/32). Both final JSON exports error_summary empty. Simulated acceptance is a historical measurement contract.

### Retained output and validation examples

- [dsv41-prefill-graph-kv-headroom/010-gsm8k.jsonl](../dsv41-prefill-graph-kv-headroom/content/items/artifacts/010-gsm8k.jsonl)
- [dsv41-prefill-graph-kv-headroom/011-needle128k.jsonl](../dsv41-prefill-graph-kv-headroom/content/items/artifacts/011-needle128k.jsonl)
- [dsv41-prefill-graph-kv-headroom/012-needle16k.jsonl](../dsv41-prefill-graph-kv-headroom/content/items/artifacts/012-needle16k.jsonl)
- [dsv41-prefill-graph-kv-headroom/013-needle64k.jsonl](../dsv41-prefill-graph-kv-headroom/content/items/artifacts/013-needle64k.jsonl)
- [008-gsm8k.jsonl](content/items/artifacts/008-gsm8k.jsonl)
- [009-needle128k.jsonl](content/items/artifacts/009-needle128k.jsonl)
- [010-needle16k.jsonl](content/items/artifacts/010-needle16k.jsonl)
- [011-needle64k.jsonl](content/items/artifacts/011-needle64k.jsonl)
- [018-compare.txt](content/items/artifacts/018-compare.txt)
- [021-steplog.txt](content/items/artifacts/021-steplog.txt)
- [037-compare.txt](content/items/artifacts/037-compare.txt)
- [040-steplog.txt](content/items/artifacts/040-steplog.txt)

## Reproduction

Match the d04 and warmed d05-r2 node and C832 workload. Preserve their respective simulated acceptance lengths of 3.26 and 3.51. Compare matched decode steps, request slopes and interactivity.

The retained commands also switch on the source's runtime overlay modules. Each `.pth` file imports its module when Python starts, and the module patches vLLM only when the command sets its switch (`VPD_*`, `AUX_STREAM_PRIORITY` or `VLLM_UVA_VMM`). The source launcher mounted each `.py` and `.pth` pair into the engine's site-packages. The retained pairs are the source revision's files, committed before these runs and unchanged since; the engine logs name each active module.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, rebuild the recorded engine image with the [shared DSv4.1 vLLM image recipe](../dsv41-original-pd-queue-sweep/content/items/code/README.md), start the deployment from the retained commands with its [launcher](../dsv41-original-pd-queue-sweep/content/items/code/launch_1p1d.sh) and the values the recipe lists for these runs, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-c17-k4.sh](content/items/artifacts/001-c17-k4.sh)
- [012-benchmark_command.txt](content/items/artifacts/012-benchmark_command.txt)
- [015-runtime.env](content/items/artifacts/015-runtime.env)
- [017-arm.sh](content/items/artifacts/017-arm.sh)
- [024-decode.cmd](content/items/artifacts/024-decode.cmd)
- [027-prefill.cmd](content/items/artifacts/027-prefill.cmd)
- [031-benchmark_command.txt](content/items/artifacts/031-benchmark_command.txt)
- [034-runtime.env](content/items/artifacts/034-runtime.env)
- [036-arm.sh](content/items/artifacts/036-arm.sh)
- [043-decode.cmd](content/items/artifacts/043-decode.cmd)
- [046-prefill.cmd](content/items/artifacts/046-prefill.cmd)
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
| `WIKI_PATH_001` | `source ${WIKI_PATH_001}` | [001-c17-k4.sh](content/items/artifacts/001-c17-k4.sh) (line 7) |
| `WIKI_PATH_002` | `MODEL=${WIKI_PATH_002}` | [015-runtime.env](content/items/artifacts/015-runtime.env) (line 2) |
| `WIKI_PATH_016` | `${WIKI_PATH_016} profile --url http://192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4` | [012-benchmark_command.txt](content/items/artifacts/012-benchmark_command.txt) (line 1) |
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
| `WIKI_PATH_027` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_027}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_028} VPD_STEPLOG_FLUSH_S=0 VP` | [017-arm.sh](content/items/artifacts/017-arm.sh) (line 14) |
| `WIKI_PATH_028` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_027}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_028} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [017-arm.sh](content/items/artifacts/017-arm.sh) (line 14) |
| `WIKI_PATH_029` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_029}","torch_profiler_with_stack":false}')` | [017-arm.sh](content/items/artifacts/017-arm.sh) (line 15) |
| `WIKI_PATH_030` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_030}","torch_profiler_with_stack":false}')` | [017-arm.sh](content/items/artifacts/017-arm.sh) (line 16) |
| `WIKI_PATH_031` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_031} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=/us` | [024-decode.cmd](content/items/artifacts/024-decode.cmd) (line 2) |
| `WIKI_PATH_032` | `ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=/usr/local/lib/libhip_gem_alloc.so:${WIKI_PATH_032} ABRT_BT_DIR=${WIKI_PATH_033} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESH` | [024-decode.cmd](content/items/artifacts/024-decode.cmd) (line 2) |
| `WIKI_PATH_033` | `OAD=/usr/local/lib/libhip_gem_alloc.so:${WIKI_PATH_032} ABRT_BT_DIR=${WIKI_PATH_033} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY` | [024-decode.cmd](content/items/artifacts/024-decode.cmd) (line 2) |
| `WIKI_PATH_034` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_034}\"\,\"torch_profiler_with_stack\":false\}` | [024-decode.cmd](content/items/artifacts/024-decode.cmd) (line 2) |
| `WIKI_PATH_037` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_037} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock` | [027-prefill.cmd](content/items/artifacts/027-prefill.cmd) (line 2) |
| `WIKI_PATH_038` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_038}\"\,\"torch_profiler_with_stack\":false\}` | [027-prefill.cmd](content/items/artifacts/027-prefill.cmd) (line 2) |
| `WIKI_PATH_040` | `:31300/metrics http://192.0.2.1:31301/metrics --output-artifact-dir ${WIKI_PATH_040} --public-dataset semianalysis_cc_traces_weka_062126` | [031-benchmark_command.txt](content/items/artifacts/031-benchmark_command.txt) (line 1) |
| `WIKI_PATH_041` | `RESULT_DIR=${WIKI_PATH_041}` | [034-runtime.env](content/items/artifacts/034-runtime.env) (line 14) |
| `WIKI_PATH_042` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_042}` | [034-runtime.env](content/items/artifacts/034-runtime.env) (line 16) |
| `WIKI_PATH_043` | `source ${WIKI_PATH_043}` | [036-arm.sh](content/items/artifacts/036-arm.sh) (line 10) |
| `WIKI_PATH_044` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_044}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_045} VPD_STEPLOG_FLUSH_S=0 VP` | [036-arm.sh](content/items/artifacts/036-arm.sh) (line 17) |
| `WIKI_PATH_045` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_044}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_045} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [036-arm.sh](content/items/artifacts/036-arm.sh) (line 17) |
| `WIKI_PATH_046` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_046}","torch_profiler_with_stack":false}')` | [036-arm.sh](content/items/artifacts/036-arm.sh) (line 18) |
| `WIKI_PATH_047` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_047}","torch_profiler_with_stack":false}')` | [036-arm.sh](content/items/artifacts/036-arm.sh) (line 19) |
| `WIKI_PATH_048` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_048} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=/us` | [043-decode.cmd](content/items/artifacts/043-decode.cmd) (line 2) |
| `WIKI_PATH_049` | `ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=/usr/local/lib/libhip_gem_alloc.so:${WIKI_PATH_049} ABRT_BT_DIR=${WIKI_PATH_050} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESH` | [043-decode.cmd](content/items/artifacts/043-decode.cmd) (line 2) |
| `WIKI_PATH_050` | `OAD=/usr/local/lib/libhip_gem_alloc.so:${WIKI_PATH_049} ABRT_BT_DIR=${WIKI_PATH_050} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY` | [043-decode.cmd](content/items/artifacts/043-decode.cmd) (line 2) |
| `WIKI_PATH_051` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_051}\"\,\"torch_profiler_with_stack\":false\}` | [043-decode.cmd](content/items/artifacts/043-decode.cmd) (line 2) |
| `WIKI_PATH_053` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_053} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock` | [046-prefill.cmd](content/items/artifacts/046-prefill.cmd) (line 2) |
| `WIKI_PATH_054` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_054}\"\,\"torch_profiler_with_stack\":false\}` | [046-prefill.cmd](content/items/artifacts/046-prefill.cmd) (line 2) |

## Limitations

The initial d05 warmup deadlocked. The successful rerun inherited its gate from d03. A simulation cannot establish native acceptance.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-c17-k4.sh](content/items/artifacts/001-c17-k4.sh)
- [dsv41-prefill-graph-kv-headroom/010-gsm8k.jsonl](../dsv41-prefill-graph-kv-headroom/content/items/artifacts/010-gsm8k.jsonl)
- [dsv41-prefill-graph-kv-headroom/011-needle128k.jsonl](../dsv41-prefill-graph-kv-headroom/content/items/artifacts/011-needle128k.jsonl)
- [dsv41-prefill-graph-kv-headroom/012-needle16k.jsonl](../dsv41-prefill-graph-kv-headroom/content/items/artifacts/012-needle16k.jsonl)
- [dsv41-prefill-graph-kv-headroom/013-needle64k.jsonl](../dsv41-prefill-graph-kv-headroom/content/items/artifacts/013-needle64k.jsonl)
- [006-decode.log.gz](content/items/artifacts/006-decode.log.gz)
- [007-prefill.log.gz](content/items/artifacts/007-prefill.log.gz)
- [008-gsm8k.jsonl](content/items/artifacts/008-gsm8k.jsonl)
- [009-needle128k.jsonl](content/items/artifacts/009-needle128k.jsonl)
- [010-needle16k.jsonl](content/items/artifacts/010-needle16k.jsonl)
- [011-needle64k.jsonl](content/items/artifacts/011-needle64k.jsonl)
- [012-benchmark_command.txt](content/items/artifacts/012-benchmark_command.txt)
- [013-profile_export_aiperf.json](content/items/artifacts/013-profile_export_aiperf.json)
- [015-runtime.env](content/items/artifacts/015-runtime.env)
- [017-arm.sh](content/items/artifacts/017-arm.sh)
- [018-compare.txt](content/items/artifacts/018-compare.txt)
- [021-steplog.txt](content/items/artifacts/021-steplog.txt)
- [024-decode.cmd](content/items/artifacts/024-decode.cmd)
- [025-decode.log.gz](content/items/artifacts/025-decode.log.gz)
- [027-prefill.cmd](content/items/artifacts/027-prefill.cmd)
- [028-prefill.log.gz](content/items/artifacts/028-prefill.log.gz)
- [031-benchmark_command.txt](content/items/artifacts/031-benchmark_command.txt)
- [032-profile_export_aiperf.json](content/items/artifacts/032-profile_export_aiperf.json)
- [034-runtime.env](content/items/artifacts/034-runtime.env)
- [036-arm.sh](content/items/artifacts/036-arm.sh)
- [037-compare.txt](content/items/artifacts/037-compare.txt)
- [040-steplog.txt](content/items/artifacts/040-steplog.txt)
- [043-decode.cmd](content/items/artifacts/043-decode.cmd)
- [044-decode.log.gz](content/items/artifacts/044-decode.log.gz)
- [046-prefill.cmd](content/items/artifacts/046-prefill.cmd)
- [047-prefill.log.gz](content/items/artifacts/047-prefill.log.gz)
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
