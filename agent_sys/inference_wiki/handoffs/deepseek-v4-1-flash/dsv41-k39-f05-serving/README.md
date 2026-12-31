# DeepSeek-V4.1 Flash vLLM K39 C1152 serving score and native output checks

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:capacity` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Record the K39 C1152 serving score and the separate native output checks. This is a historical record: the decode MoE table and the sourced arm chain are not in the Wiki, so the run cannot be rebuilt from the Wiki alone; the engine image has a [rebuild recipe](../dsv41-original-pd-queue-sweep/content/items/code/README.md) and the deployment a [launcher](../dsv41-original-pd-queue-sweep/content/items/code/launch_1p1d.sh).

## Run and environment

1P1D on 4 MI355X (P DP2 + D DP2, TP1), k39 includes D A4W4 with FP4 dispatch and P32k step/GMU .93; C1152; relevant runtime fixes inherited. The AgentX timing used simulated acceptance 2.43.

Original run identities: `f05-k39-c1152`.

## Results

Independent cluster B reproduction k39 @C1152 scored 820,846 tok/s/GPU; 95,475 completed requests, 11,829,343,212 input and 89,164,446 output tokens, benchmark duration 3629.945160192s over 4 GPUs; raw score arithmetic 820,846.3. P waits/rank 64.134/62.702, D running 381.228/380.746; server histogram count 95,920. Compare client and server windows.

Comparison: The f05 reproduction was on another cluster. The earlier measurements were 827,487 (F/060) and 828,090 (H/030) tok/s/GPU.

Validation: The f05 native gate had 194/200 correct GSM8K answers and 32/32 needles at each of 16k, 64k and 128k. The score export had an empty error summary.

### Retained output and validation examples

- [001-gsm8k.jsonl](content/items/artifacts/001-gsm8k.jsonl)
- [002-needle128k.jsonl](content/items/artifacts/002-needle128k.jsonl)
- [003-needle16k.jsonl](content/items/artifacts/003-needle16k.jsonl)
- [004-needle64k.jsonl](content/items/artifacts/004-needle64k.jsonl)
- [011-compare.txt](content/items/artifacts/011-compare.txt)
- [014-steplog.txt](content/items/artifacts/014-steplog.txt)
- 023-steps-r0-10459.csv.gz (gzip parts) [01](content/items/artifacts/023-steps-r0-10459.csv.part001-of-011.gz) [02](content/items/artifacts/023-steps-r0-10459.csv.part002-of-011.gz) [03](content/items/artifacts/023-steps-r0-10459.csv.part003-of-011.gz) [04](content/items/artifacts/023-steps-r0-10459.csv.part004-of-011.gz) [05](content/items/artifacts/023-steps-r0-10459.csv.part005-of-011.gz) [06](content/items/artifacts/023-steps-r0-10459.csv.part006-of-011.gz) [07](content/items/artifacts/023-steps-r0-10459.csv.part007-of-011.gz) [08](content/items/artifacts/023-steps-r0-10459.csv.part008-of-011.gz) [09](content/items/artifacts/023-steps-r0-10459.csv.part009-of-011.gz) [10](content/items/artifacts/023-steps-r0-10459.csv.part010-of-011.gz) [11](content/items/artifacts/023-steps-r0-10459.csv.part011-of-011.gz)
- [024-steps-r0-498.csv.gz](content/items/artifacts/024-steps-r0-498.csv.gz)
- 025-steps-r1-10462.csv.gz (gzip parts) [01](content/items/artifacts/025-steps-r1-10462.csv.part001-of-010.gz) [02](content/items/artifacts/025-steps-r1-10462.csv.part002-of-010.gz) [03](content/items/artifacts/025-steps-r1-10462.csv.part003-of-010.gz) [04](content/items/artifacts/025-steps-r1-10462.csv.part004-of-010.gz) [05](content/items/artifacts/025-steps-r1-10462.csv.part005-of-010.gz) [06](content/items/artifacts/025-steps-r1-10462.csv.part006-of-010.gz) [07](content/items/artifacts/025-steps-r1-10462.csv.part007-of-010.gz) [08](content/items/artifacts/025-steps-r1-10462.csv.part008-of-010.gz) [09](content/items/artifacts/025-steps-r1-10462.csv.part009-of-010.gz) [10](content/items/artifacts/025-steps-r1-10462.csv.part010-of-010.gz)
- [026-steps-r1-501.csv.gz](content/items/artifacts/026-steps-r1-501.csv.gz)
- [027-steps-r0-481.csv.gz](content/items/artifacts/027-steps-r0-481.csv.gz)
- [028-steps-r1-482.csv.gz](content/items/artifacts/028-steps-r1-482.csv.gz)

## Reproduction

Each numbered set represents one logical stream. Concatenate the gzip members in numeric order before parsing. For example, from this directory run `gzip -dc content/items/artifacts/023-steps-r0-10459.csv.part*.gz` to stream the first set to stdout. [SOURCE.json](SOURCE.json) records the ordered paths, compressed member digests and SHA-256 of the unpacked projection.

Recount the native GSM8K and three needle cohorts. Divide completed input plus output tokens by the recorded client duration and four GPUs. The retained commands record the f05 engine flags, prefill step size and four-GPU placement; [result.json](content/result.json) lists the inputs a rerun would also need.

The retained commands also switch on the source's runtime overlay modules. Each `.pth` file imports its module when Python starts, and the module patches vLLM only when the command sets its switch (`VPD_*`, `AUX_STREAM_PRIORITY` or `VLLM_UVA_VMM`). The source launcher mounted each `.py` and `.pth` pair into the engine's site-packages. The retained pairs are the source revision's files, committed before these runs and unchanged since; the engine logs name each active module. Only the private fallback vendor path in p_smla_rope.py is replaced by an alias. p_smla_rope.py and d_smla_flydsl.py load the vendored aiter#7997 and aiter#8366 kernel files. Those four files are unchanged upstream files and are not shipped: the file lists below give their ROCm/aiter commit and path. To rebuild the vendor directories, fetch them into `instr/vendor/aiter7997-b7c8a1cc/` and `instr/vendor/aiter8366-468965bd/` under the same paths. Their SOURCE.txt records are retained.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, rebuild the recorded engine image with the [shared DSv4.1 vLLM image recipe](../dsv41-original-pd-queue-sweep/content/items/code/README.md), start the deployment from the retained commands with its [launcher](../dsv41-original-pd-queue-sweep/content/items/code/launch_1p1d.sh) and the values the recipe lists for these runs, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [005-benchmark_command.txt](content/items/artifacts/005-benchmark_command.txt)
- [008-runtime.env](content/items/artifacts/008-runtime.env)
- [010-arm.sh](content/items/artifacts/010-arm.sh)
- [016-arm.sh](content/items/artifacts/016-arm.sh)
- [017-decode.cmd](content/items/artifacts/017-decode.cmd)
- [020-prefill.cmd](content/items/artifacts/020-prefill.cmd)
- [dsv41-spf-lookahead-b020/016-p_spf.pth](../dsv41-spf-lookahead-b020/content/items/artifacts/016-p_spf.pth)
- [dsv41-spf-lookahead-b020/017-p_spf.py](../dsv41-spf-lookahead-b020/content/items/artifacts/017-p_spf.py)
- [034-p_moe_chunk2.pth](content/items/artifacts/034-p_moe_chunk2.pth)
- [035-p_moe_chunk2.py](content/items/artifacts/035-p_moe_chunk2.py)
- [036-p_fp8_combine.pth](content/items/artifacts/036-p_fp8_combine.pth)
- [037-p_fp8_combine.py](content/items/artifacts/037-p_fp8_combine.py)
- [038-p_fp4_passthrough.pth](content/items/artifacts/038-p_fp4_passthrough.pth)
- [039-p_fp4_passthrough.py](content/items/artifacts/039-p_fp4_passthrough.py)
- [040-mxfp4_quant_rt.pth](content/items/artifacts/040-mxfp4_quant_rt.pth)
- [041-mxfp4_quant_rt.py](content/items/artifacts/041-mxfp4_quant_rt.py)
- [042-p_smla_rope.pth](content/items/artifacts/042-p_smla_rope.pth)
- [043-p_smla_rope.py](content/items/artifacts/043-p_smla_rope.py)
- [044-SOURCE.txt](content/items/artifacts/044-SOURCE.txt)
- 045-sparse_mla.py: not shipped, unchanged upstream file. ROCm/aiter `b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7` (PR #7997 head), [aiter/ops/triton/attention/sparse_mla.py](https://github.com/ROCm/aiter/blob/b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7/aiter/ops/triton/attention/sparse_mla.py)
- 046-sparse_mla_fp8.py: not shipped, unchanged upstream file. ROCm/aiter `b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7` (PR #7997 head), [aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py](https://github.com/ROCm/aiter/blob/b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7/aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py)
- [047-d_a4w4_dispatch.pth](content/items/artifacts/047-d_a4w4_dispatch.pth)
- [048-d_a4w4_dispatch.py](content/items/artifacts/048-d_a4w4_dispatch.py)
- [049-d_topk_single.pth](content/items/artifacts/049-d_topk_single.pth)
- [050-d_topk_single.py](content/items/artifacts/050-d_topk_single.py)
- [051-d_smla_flydsl.pth](content/items/artifacts/051-d_smla_flydsl.pth)
- [052-d_smla_flydsl.py](content/items/artifacts/052-d_smla_flydsl.py)
- [053-SOURCE.txt](content/items/artifacts/053-SOURCE.txt)
- 054-sparse_mla_decode_fp8_h64.py: not shipped, unchanged upstream file. ROCm/aiter `468965bd36ff68d9f5a9860c7fa9bf6d318be671` (PR #8366 head), [aiter/ops/flydsl/sparse_mla_decode_fp8_h64.py](https://github.com/ROCm/aiter/blob/468965bd36ff68d9f5a9860c7fa9bf6d318be671/aiter/ops/flydsl/sparse_mla_decode_fp8_h64.py)
- 055-sparse_mla_decode_fp8_h64.py: not shipped, unchanged upstream file. ROCm/aiter `468965bd36ff68d9f5a9860c7fa9bf6d318be671` (PR #8366 head), [aiter/ops/flydsl/kernels/sparse_mla_decode_fp8_h64.py](https://github.com/ROCm/aiter/blob/468965bd36ff68d9f5a9860c7fa9bf6d318be671/aiter/ops/flydsl/kernels/sparse_mla_decode_fp8_h64.py)
- [056-d_alloc_cushion.pth](content/items/artifacts/056-d_alloc_cushion.pth)
- [057-d_alloc_cushion.py](content/items/artifacts/057-d_alloc_cushion.py)
- [dsv41-decode-workspace-e06b/050-fp8_combine_g.pth](../dsv41-decode-workspace-e06b/content/items/artifacts/050-fp8_combine_g.pth)
- [dsv41-vllm-fp8-combine-collective/001-fp8_combine_g.py](../dsv41-vllm-fp8-combine-collective/content/items/artifacts/001-fp8_combine_g.py)
- [dsv41-k39-trace-step-replay/vpd_steplog.pth](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.pth)
- [dsv41-k39-trace-step-replay/vpd_steplog.py](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.py)
- [dsv41-decode-workspace-e06b/054-aux_prio.pth](../dsv41-decode-workspace-e06b/content/items/artifacts/054-aux_prio.pth)
- [dsv41-prefill-shared-expert-aux/002-aux_prio.py](../dsv41-prefill-shared-expert-aux/content/items/artifacts/002-aux_prio.py)
- [dsv41-uva-vmm-r14/001-uva_vmm.pth](../dsv41-uva-vmm-r14/content/items/artifacts/001-uva_vmm.pth)
- [dsv41-uva-vmm-r14/002-uva_vmm.py](../dsv41-uva-vmm-r14/content/items/artifacts/002-uva_vmm.py)
- [decode-fmoe-a4map4096to2048s-rows.csv](content/items/code/decode-fmoe-a4map4096to2048s-rows.csv)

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
| `WIKI_PATH_013` | `source ${WIKI_PATH_013}` | [010-arm.sh](content/items/artifacts/010-arm.sh) (line 6) |
| `WIKI_PATH_014` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015} VPD_STEPLOG_FLUSH_S=0 VP` | [010-arm.sh](content/items/artifacts/010-arm.sh) (line 13) |
| `WIKI_PATH_015` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [010-arm.sh](content/items/artifacts/010-arm.sh) (line 13) |
| `WIKI_PATH_016` | `MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_016} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${W` | [017-decode.cmd](content/items/artifacts/017-decode.cmd) (line 2) |
| `WIKI_PATH_017` | `6} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_017} ABRT_BT_DIR=${WIKI_PATH_018} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESH` | [017-decode.cmd](content/items/artifacts/017-decode.cmd) (line 2) |
| `WIKI_PATH_018` | `VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_017} ABRT_BT_DIR=${WIKI_PATH_018} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY` | [017-decode.cmd](content/items/artifacts/017-decode.cmd) (line 2) |
| `WIKI_PATH_019` | `VPD_D_A4W4_MIN_TOKENS=513 VPD_D_A4W4_QUANT=triton AITER_CONFIG_FMOE=${WIKI_PATH_019} VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576 VPD_STEPLOG_DIR=${WIKI` | [017-decode.cmd](content/items/artifacts/017-decode.cmd) (line 2) |
| `WIKI_PATH_025` | `MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_025} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock` | [020-prefill.cmd](content/items/artifacts/020-prefill.cmd) (line 2) |
| `WIKI_PATH_029` | `_W_VENDOR = os.environ.get("WIKI_PATH_029", "")` | [043-p_smla_rope.py](content/items/artifacts/043-p_smla_rope.py) (line 53) |

## Limitations

The server histogram covers a different window from the client score. Earlier K39 deployments used a different allocation.

The decode leg's AITER_CONFIG_FMOE table, tune/dmoe/a4map4096to2048s/tuned_fmoe.csv, was generated on cluster B ([030-LOG-CLUSTER-B-1202.md](content/items/artifacts/030-LOG-CLUSTER-B-1202.md) line 54) with the source's make_dmoe_csv.py --act fp4 --map 4096=2048,512=256,8=2 ([010-arm.sh](content/items/artifacts/010-arm.sh) line 5) and was not retained. That generator, run in the engine image, copies the merged aiter fused-MoE table and changes only the decode routed-MoE a4w4 rows: the rows for tokens 8, 512 and 4096 take all columns but the token from the rows for tokens 2, 256 and 2048. [decode-fmoe-a4map4096to2048s-rows.csv](content/items/code/decode-fmoe-a4map4096to2048s-rows.csv) holds the CSV header and those three rows, from the table of the same name that the source generated on cluster A (derived from Infera 0462ce11e; not verified identical to the cluster B table). To rebuild the table, take the merged table that aiter builds in the image (the source generator read it from /tmp/aiter_configs/tuned_fmoe.csv), replace its rows with the same cu_num, token, model_dim, inter_dim, expert, topk and q_dtype_a by these rows, and point AITER_CONFIG_FMOE at the result. This is a functional rebuild of the table, not a byte-identical one.

The retained k39 arm (010-arm.sh, 016-arm.sh) sources the source's k38 arm, which sources 29 earlier arm files (derived from Infera 0462ce11e). Resolved at that revision, the chain sets exactly the prefill and decode environment and the trailing engine arguments recorded in [017-decode.cmd](content/items/artifacts/017-decode.cmd) and [020-prefill.cmd](content/items/artifacts/020-prefill.cmd), with the same prefill and decode memory fractions, draft length and acceptance, so those two commands are the rerun input for the engine settings. Beyond them the chain adds only container inputs: seven of the retained overlay pairs (p_spf, p_smla_rope, d_topk_single, d_smla_flydsl, d_alloc_cushion, mxfp4_quant_rt and d_a4w4_dispatch) in site-packages, the aiter#7997 vendor directory read-only at /opt/vpd/aiter7997-b7c8a1cc, the two aiter#8366 files read-only over the image's aiter/ops/flydsl/ (044-SOURCE.txt and 053-SOURCE.txt), the decode table directory read-only at the path AITER_CONFIG_FMOE names, and the diagnostic crash-backtrace shim built from the shipped [abrt_bt.c](../dsv41-original-pd-queue-sweep/content/items/code/abrt_bt.c) at the path that the decode command's LD_PRELOAD names. That arm chain is not in the Wiki; the [shared DSv4.1 vLLM image recipe](../dsv41-original-pd-queue-sweep/content/items/code/README.md) rebuilds the engine image, and its [launcher](../dsv41-original-pd-queue-sweep/content/items/code/launch_1p1d.sh) starts the deployment from the two commands.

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
- [014-steplog.txt](content/items/artifacts/014-steplog.txt)
- [016-arm.sh](content/items/artifacts/016-arm.sh)
- [017-decode.cmd](content/items/artifacts/017-decode.cmd)
- [018-decode.log.gz](content/items/artifacts/018-decode.log.gz)
- [020-prefill.cmd](content/items/artifacts/020-prefill.cmd)
- [021-prefill.log.gz](content/items/artifacts/021-prefill.log.gz)
- 023-steps-r0-10459.csv.gz (gzip parts) [01](content/items/artifacts/023-steps-r0-10459.csv.part001-of-011.gz) [02](content/items/artifacts/023-steps-r0-10459.csv.part002-of-011.gz) [03](content/items/artifacts/023-steps-r0-10459.csv.part003-of-011.gz) [04](content/items/artifacts/023-steps-r0-10459.csv.part004-of-011.gz) [05](content/items/artifacts/023-steps-r0-10459.csv.part005-of-011.gz) [06](content/items/artifacts/023-steps-r0-10459.csv.part006-of-011.gz) [07](content/items/artifacts/023-steps-r0-10459.csv.part007-of-011.gz) [08](content/items/artifacts/023-steps-r0-10459.csv.part008-of-011.gz) [09](content/items/artifacts/023-steps-r0-10459.csv.part009-of-011.gz) [10](content/items/artifacts/023-steps-r0-10459.csv.part010-of-011.gz) [11](content/items/artifacts/023-steps-r0-10459.csv.part011-of-011.gz)
- [024-steps-r0-498.csv.gz](content/items/artifacts/024-steps-r0-498.csv.gz)
- 025-steps-r1-10462.csv.gz (gzip parts) [01](content/items/artifacts/025-steps-r1-10462.csv.part001-of-010.gz) [02](content/items/artifacts/025-steps-r1-10462.csv.part002-of-010.gz) [03](content/items/artifacts/025-steps-r1-10462.csv.part003-of-010.gz) [04](content/items/artifacts/025-steps-r1-10462.csv.part004-of-010.gz) [05](content/items/artifacts/025-steps-r1-10462.csv.part005-of-010.gz) [06](content/items/artifacts/025-steps-r1-10462.csv.part006-of-010.gz) [07](content/items/artifacts/025-steps-r1-10462.csv.part007-of-010.gz) [08](content/items/artifacts/025-steps-r1-10462.csv.part008-of-010.gz) [09](content/items/artifacts/025-steps-r1-10462.csv.part009-of-010.gz) [10](content/items/artifacts/025-steps-r1-10462.csv.part010-of-010.gz)
- [026-steps-r1-501.csv.gz](content/items/artifacts/026-steps-r1-501.csv.gz)
- [027-steps-r0-481.csv.gz](content/items/artifacts/027-steps-r0-481.csv.gz)
- [028-steps-r1-482.csv.gz](content/items/artifacts/028-steps-r1-482.csv.gz)
- [030-LOG-CLUSTER-B-1202.md](content/items/artifacts/030-LOG-CLUSTER-B-1202.md)
- [031-LOG.md](content/items/artifacts/031-LOG.md)
- [dsv41-spf-lookahead-b020/016-p_spf.pth](../dsv41-spf-lookahead-b020/content/items/artifacts/016-p_spf.pth)
- [dsv41-spf-lookahead-b020/017-p_spf.py](../dsv41-spf-lookahead-b020/content/items/artifacts/017-p_spf.py)
- [034-p_moe_chunk2.pth](content/items/artifacts/034-p_moe_chunk2.pth)
- [035-p_moe_chunk2.py](content/items/artifacts/035-p_moe_chunk2.py)
- [036-p_fp8_combine.pth](content/items/artifacts/036-p_fp8_combine.pth)
- [037-p_fp8_combine.py](content/items/artifacts/037-p_fp8_combine.py)
- [038-p_fp4_passthrough.pth](content/items/artifacts/038-p_fp4_passthrough.pth)
- [039-p_fp4_passthrough.py](content/items/artifacts/039-p_fp4_passthrough.py)
- [040-mxfp4_quant_rt.pth](content/items/artifacts/040-mxfp4_quant_rt.pth)
- [041-mxfp4_quant_rt.py](content/items/artifacts/041-mxfp4_quant_rt.py)
- [042-p_smla_rope.pth](content/items/artifacts/042-p_smla_rope.pth)
- [043-p_smla_rope.py](content/items/artifacts/043-p_smla_rope.py)
- [044-SOURCE.txt](content/items/artifacts/044-SOURCE.txt)
- 045-sparse_mla.py: not shipped, unchanged upstream file. ROCm/aiter `b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7` (PR #7997 head), [aiter/ops/triton/attention/sparse_mla.py](https://github.com/ROCm/aiter/blob/b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7/aiter/ops/triton/attention/sparse_mla.py)
- 046-sparse_mla_fp8.py: not shipped, unchanged upstream file. ROCm/aiter `b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7` (PR #7997 head), [aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py](https://github.com/ROCm/aiter/blob/b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7/aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py)
- [047-d_a4w4_dispatch.pth](content/items/artifacts/047-d_a4w4_dispatch.pth)
- [048-d_a4w4_dispatch.py](content/items/artifacts/048-d_a4w4_dispatch.py)
- [049-d_topk_single.pth](content/items/artifacts/049-d_topk_single.pth)
- [050-d_topk_single.py](content/items/artifacts/050-d_topk_single.py)
- [051-d_smla_flydsl.pth](content/items/artifacts/051-d_smla_flydsl.pth)
- [052-d_smla_flydsl.py](content/items/artifacts/052-d_smla_flydsl.py)
- [053-SOURCE.txt](content/items/artifacts/053-SOURCE.txt)
- 054-sparse_mla_decode_fp8_h64.py: not shipped, unchanged upstream file. ROCm/aiter `468965bd36ff68d9f5a9860c7fa9bf6d318be671` (PR #8366 head), [aiter/ops/flydsl/sparse_mla_decode_fp8_h64.py](https://github.com/ROCm/aiter/blob/468965bd36ff68d9f5a9860c7fa9bf6d318be671/aiter/ops/flydsl/sparse_mla_decode_fp8_h64.py)
- 055-sparse_mla_decode_fp8_h64.py: not shipped, unchanged upstream file. ROCm/aiter `468965bd36ff68d9f5a9860c7fa9bf6d318be671` (PR #8366 head), [aiter/ops/flydsl/kernels/sparse_mla_decode_fp8_h64.py](https://github.com/ROCm/aiter/blob/468965bd36ff68d9f5a9860c7fa9bf6d318be671/aiter/ops/flydsl/kernels/sparse_mla_decode_fp8_h64.py)
- [056-d_alloc_cushion.pth](content/items/artifacts/056-d_alloc_cushion.pth)
- [057-d_alloc_cushion.py](content/items/artifacts/057-d_alloc_cushion.py)
- [dsv41-decode-workspace-e06b/050-fp8_combine_g.pth](../dsv41-decode-workspace-e06b/content/items/artifacts/050-fp8_combine_g.pth)
- [dsv41-vllm-fp8-combine-collective/001-fp8_combine_g.py](../dsv41-vllm-fp8-combine-collective/content/items/artifacts/001-fp8_combine_g.py)
- [dsv41-k39-trace-step-replay/vpd_steplog.pth](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.pth)
- [dsv41-k39-trace-step-replay/vpd_steplog.py](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.py)
- [dsv41-decode-workspace-e06b/054-aux_prio.pth](../dsv41-decode-workspace-e06b/content/items/artifacts/054-aux_prio.pth)
- [dsv41-prefill-shared-expert-aux/002-aux_prio.py](../dsv41-prefill-shared-expert-aux/content/items/artifacts/002-aux_prio.py)
- [dsv41-uva-vmm-r14/001-uva_vmm.pth](../dsv41-uva-vmm-r14/content/items/artifacts/001-uva_vmm.pth)
- [dsv41-uva-vmm-r14/002-uva_vmm.py](../dsv41-uva-vmm-r14/content/items/artifacts/002-uva_vmm.py)
- [decode-fmoe-a4map4096to2048s-rows.csv](content/items/code/decode-fmoe-a4map4096to2048s-rows.csv)
