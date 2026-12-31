# DeepSeek-V4.1 Flash vLLM prefill KV headroom with graph capture disabled

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:capacity` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:cache` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Measure prefill KV space reclaimed by disabling unused graph capture.

## Run and environment

DeepSeek-V4.1 Flash vLLM MI355X, P/D DP2+TP1, naive DP AG/RS, P 16k eager steps, D graph mode remains FULL_DECODE_ONLY. The early c1/c2 allocation probe belongs to the invalid P-FP4 dequant epoch; allocation is measured at startup before that arithmetic executes. Corrected c15/k39 adoption and independent accuracy demonstrate validity of the graph setting.

Original run identities: `a02-c1-c768`, `a03-c2-c768`, `d03-c15-p4pass-c832-n04`, `f05-k39-c1152`.

## Results

Single graph-mode change: P available KV 75.94 -> 88.36 GiB (+12.42 GiB, +16.36%); rank 0 KV capacity 37,269,384 -> 43,365,164 tokens (+16.35%). Old P graph capture allocated 12.20 and 11.52 GiB on rank 0. Corrected c15 retained graph NONE and allocated 88.84 GiB / 43,600,963 KV tokens per rank; corrected k39/f05 retained NONE at a different 32k-step shape with 90.62 GiB. Serving context: the same single-variable a02 -> a03 pair at C768 scored 543,140 -> 535,049 tok/s/GPU (−1.5%). P prompt-token sources GPU/UMBP/computed moved 70.29/25.38/4.33% -> 74.14/21.43/4.43%, so the extra GPU cache displaced UMBP hits without reducing recompute, and the source did not adopt the change at C768. Its later adoption from c11 bundled it with a UMBP 800 GB pool (b04 at C832); the source has no isolated positive serving test. Scope: capacity result only.

Comparison: a02 c1 with P PIECEWISE graph vs a03 c2 with --compilation-config {"cudagraph_mode":"NONE"} as the sole arm change. Exact P startup KV allocations in the raw logs. c15 and f05 are subsequent correctness-qualified deployments, not performance controls for the old pair.

Validation: Source LOG:128 marks the b3..d02 P numerics incorrect (FP4 dequantization bug) but states that their throughput numbers were not affected; the a02 -> a03 serving result is kept as adverse context, and no old E2E improvement is admitted. Actual d03 retained gate GSM8K 196/200 and needles 32/32 at 16k,64k,128k. f05 GSM8K 194/200, all those needles 32/32. Both actual command lines specify P NONE and independent D FULL_DECODE_ONLY.

## Reproduction

Read startup KV on a02 and a03 with identical 16k P steps and independent D graph mode. Confirm the later corrected c15 and f05 commands still set P graph mode to NONE. Recount their native gates.

The a02 and a03 prefill commands are kept as reading copies, [a02-c1-c768-prefill.cmd.txt](content/items/code/a02-c1-c768-prefill.cmd.txt) and [a03-c2-c768-prefill.cmd.txt](content/items/code/a03-c2-c768-prefill.cmd.txt) (derived from Infera 0462ce11e). Apart from the timestamp and the run directory they differ only in --compilation-config, and both set --max-num-batched-tokens 16384. They also switch on the source's prefill FP4 dispatch overlay (VPD_P_FP4_DISPATCH), which is not shipped; both runs belong to the invalid P-FP4 dequantization epoch, and the startup KV allocation is measured before that arithmetic executes.

The retained d03 and f05 commands also switch on the source's runtime overlay modules. Each `.pth` file imports its module when Python starts, and the module patches vLLM only when the command sets its switch (`VPD_*`, `AUX_STREAM_PRIORITY` or `VLLM_UVA_VMM`). The source launcher mounted each `.py` and `.pth` pair into the engine's site-packages. The retained pairs are the source revision's files, committed before these runs and unchanged since; the engine logs name each active module. Only the private fallback vendor path in p_smla_rope.py is replaced by an alias. p_smla_rope.py and d_smla_flydsl.py load the vendored aiter#7997 and aiter#8366 kernel files. Those four files are unchanged upstream files and are not shipped: the file lists below give their ROCm/aiter commit and path. To rebuild the vendor directories, fetch them into `instr/vendor/aiter7997-b7c8a1cc/` and `instr/vendor/aiter8366-468965bd/` under the same paths. Their SOURCE.txt records are retained.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, start the deployment from the retained commands with the DSv4.1 [launcher](../dsv41-original-pd-queue-sweep/content/items/code/launch_1p1d.sh) (the commands have its input format; these runs do not record their engine image, which the [shared DSv4.1 vLLM image recipe](../dsv41-original-pd-queue-sweep/content/items/code/README.md) rebuilds for the other serving runs), and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [002-c15-pfp4pass.sh](content/items/artifacts/002-c15-pfp4pass.sh)
- [003-c2-pnograph.sh](content/items/artifacts/003-c2-pnograph.sh)
- [014-arm.sh](content/items/artifacts/014-arm.sh)
- [015-decode.cmd](content/items/artifacts/015-decode.cmd)
- [016-prefill.cmd](content/items/artifacts/016-prefill.cmd)
- [019-decode.cmd](content/items/artifacts/019-decode.cmd)
- [020-prefill.cmd](content/items/artifacts/020-prefill.cmd)
- [dsv41-spf-lookahead-b020/016-p_spf.pth](../dsv41-spf-lookahead-b020/content/items/artifacts/016-p_spf.pth)
- [dsv41-spf-lookahead-b020/017-p_spf.py](../dsv41-spf-lookahead-b020/content/items/artifacts/017-p_spf.py)
- [dsv41-k39-f05-serving/034-p_moe_chunk2.pth](../dsv41-k39-f05-serving/content/items/artifacts/034-p_moe_chunk2.pth)
- [dsv41-k39-f05-serving/035-p_moe_chunk2.py](../dsv41-k39-f05-serving/content/items/artifacts/035-p_moe_chunk2.py)
- [dsv41-k39-f05-serving/036-p_fp8_combine.pth](../dsv41-k39-f05-serving/content/items/artifacts/036-p_fp8_combine.pth)
- [dsv41-k39-f05-serving/037-p_fp8_combine.py](../dsv41-k39-f05-serving/content/items/artifacts/037-p_fp8_combine.py)
- [dsv41-k39-f05-serving/038-p_fp4_passthrough.pth](../dsv41-k39-f05-serving/content/items/artifacts/038-p_fp4_passthrough.pth)
- [dsv41-k39-f05-serving/039-p_fp4_passthrough.py](../dsv41-k39-f05-serving/content/items/artifacts/039-p_fp4_passthrough.py)
- [dsv41-k39-f05-serving/040-mxfp4_quant_rt.pth](../dsv41-k39-f05-serving/content/items/artifacts/040-mxfp4_quant_rt.pth)
- [dsv41-k39-f05-serving/041-mxfp4_quant_rt.py](../dsv41-k39-f05-serving/content/items/artifacts/041-mxfp4_quant_rt.py)
- [dsv41-k39-f05-serving/042-p_smla_rope.pth](../dsv41-k39-f05-serving/content/items/artifacts/042-p_smla_rope.pth)
- [033-p_smla_rope.py](content/items/artifacts/033-p_smla_rope.py)
- [dsv41-k39-f05-serving/044-SOURCE.txt](../dsv41-k39-f05-serving/content/items/artifacts/044-SOURCE.txt)
- 035-sparse_mla.py: not shipped, unchanged upstream file. ROCm/aiter `b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7` (PR #7997 head), [aiter/ops/triton/attention/sparse_mla.py](https://github.com/ROCm/aiter/blob/b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7/aiter/ops/triton/attention/sparse_mla.py)
- 036-sparse_mla_fp8.py: not shipped, unchanged upstream file. ROCm/aiter `b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7` (PR #7997 head), [aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py](https://github.com/ROCm/aiter/blob/b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7/aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py)
- [dsv41-k39-f05-serving/047-d_a4w4_dispatch.pth](../dsv41-k39-f05-serving/content/items/artifacts/047-d_a4w4_dispatch.pth)
- [dsv41-k39-f05-serving/048-d_a4w4_dispatch.py](../dsv41-k39-f05-serving/content/items/artifacts/048-d_a4w4_dispatch.py)
- [dsv41-k39-f05-serving/049-d_topk_single.pth](../dsv41-k39-f05-serving/content/items/artifacts/049-d_topk_single.pth)
- [dsv41-k39-f05-serving/050-d_topk_single.py](../dsv41-k39-f05-serving/content/items/artifacts/050-d_topk_single.py)
- [dsv41-k39-f05-serving/051-d_smla_flydsl.pth](../dsv41-k39-f05-serving/content/items/artifacts/051-d_smla_flydsl.pth)
- [dsv41-k39-f05-serving/052-d_smla_flydsl.py](../dsv41-k39-f05-serving/content/items/artifacts/052-d_smla_flydsl.py)
- [dsv41-k39-f05-serving/053-SOURCE.txt](../dsv41-k39-f05-serving/content/items/artifacts/053-SOURCE.txt)
- 044-sparse_mla_decode_fp8_h64.py: not shipped, unchanged upstream file. ROCm/aiter `468965bd36ff68d9f5a9860c7fa9bf6d318be671` (PR #8366 head), [aiter/ops/flydsl/sparse_mla_decode_fp8_h64.py](https://github.com/ROCm/aiter/blob/468965bd36ff68d9f5a9860c7fa9bf6d318be671/aiter/ops/flydsl/sparse_mla_decode_fp8_h64.py)
- 045-sparse_mla_decode_fp8_h64.py: not shipped, unchanged upstream file. ROCm/aiter `468965bd36ff68d9f5a9860c7fa9bf6d318be671` (PR #8366 head), [aiter/ops/flydsl/kernels/sparse_mla_decode_fp8_h64.py](https://github.com/ROCm/aiter/blob/468965bd36ff68d9f5a9860c7fa9bf6d318be671/aiter/ops/flydsl/kernels/sparse_mla_decode_fp8_h64.py)
- [dsv41-k39-f05-serving/056-d_alloc_cushion.pth](../dsv41-k39-f05-serving/content/items/artifacts/056-d_alloc_cushion.pth)
- [dsv41-k39-f05-serving/057-d_alloc_cushion.py](../dsv41-k39-f05-serving/content/items/artifacts/057-d_alloc_cushion.py)
- [dsv41-decode-workspace-e06b/050-fp8_combine_g.pth](../dsv41-decode-workspace-e06b/content/items/artifacts/050-fp8_combine_g.pth)
- [dsv41-vllm-fp8-combine-collective/001-fp8_combine_g.py](../dsv41-vllm-fp8-combine-collective/content/items/artifacts/001-fp8_combine_g.py)
- [dsv41-k39-trace-step-replay/vpd_steplog.pth](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.pth)
- [dsv41-k39-trace-step-replay/vpd_steplog.py](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.py)
- [dsv41-decode-workspace-e06b/054-aux_prio.pth](../dsv41-decode-workspace-e06b/content/items/artifacts/054-aux_prio.pth)
- [dsv41-prefill-shared-expert-aux/002-aux_prio.py](../dsv41-prefill-shared-expert-aux/content/items/artifacts/002-aux_prio.py)
- [dsv41-uva-vmm-r14/001-uva_vmm.pth](../dsv41-uva-vmm-r14/content/items/artifacts/001-uva_vmm.pth)
- [dsv41-uva-vmm-r14/002-uva_vmm.py](../dsv41-uva-vmm-r14/content/items/artifacts/002-uva_vmm.py)
- [dsv41-decode-workspace-e06b/048-d_fp8_dispatch.pth](../dsv41-decode-workspace-e06b/content/items/artifacts/048-d_fp8_dispatch.pth)
- [dsv41-decode-workspace-e06b/049-d_fp8_dispatch.py](../dsv41-decode-workspace-e06b/content/items/artifacts/049-d_fp8_dispatch.py)
- [a02-c1-c768-prefill.cmd.txt](content/items/code/a02-c1-c768-prefill.cmd.txt)
- [a03-c2-c768-prefill.cmd.txt](content/items/code/a03-c2-c768-prefill.cmd.txt)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `source ${WIKI_PATH_001}` | [002-c15-pfp4pass.sh](content/items/artifacts/002-c15-pfp4pass.sh) (line 9) |
| `WIKI_PATH_002` | `source ${WIKI_PATH_002}` | [003-c2-pnograph.sh](content/items/artifacts/003-c2-pnograph.sh) (line 5) |
| `WIKI_PATH_004` | `# arm ${WIKI_PATH_004}` | [014-arm.sh](content/items/artifacts/014-arm.sh) (line 1) |
| `WIKI_PATH_005` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_005}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_006} VPD_STEPLOG_FLUSH_S=0 VP` | [014-arm.sh](content/items/artifacts/014-arm.sh) (line 17) |
| `WIKI_PATH_006` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_005}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_006} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [014-arm.sh](content/items/artifacts/014-arm.sh) (line 17) |
| `WIKI_PATH_007` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_007}","torch_profiler_with_stack":false}')` | [014-arm.sh](content/items/artifacts/014-arm.sh) (line 18) |
| `WIKI_PATH_008` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_008}","torch_profiler_with_stack":false}')` | [014-arm.sh](content/items/artifacts/014-arm.sh) (line 19) |
| `WIKI_PATH_009` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_009} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=/us` | [015-decode.cmd](content/items/artifacts/015-decode.cmd) (line 2) |
| `WIKI_PATH_010` | `ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=/usr/local/lib/libhip_gem_alloc.so:${WIKI_PATH_010} ABRT_BT_DIR=${WIKI_PATH_011} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESH` | [015-decode.cmd](content/items/artifacts/015-decode.cmd) (line 2) |
| `WIKI_PATH_011` | `OAD=/usr/local/lib/libhip_gem_alloc.so:${WIKI_PATH_010} ABRT_BT_DIR=${WIKI_PATH_011} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY` | [015-decode.cmd](content/items/artifacts/015-decode.cmd) (line 2) |
| `WIKI_PATH_012` | `nable-kv-events --kv-events off --host 0.0.0.0 --port 31301 --model ${WIKI_PATH_012} --served-model-name deepseek-ai/DeepSeek-V4.1-Flash --language-model` | [015-decode.cmd](content/items/artifacts/015-decode.cmd) (line 2) |
| `WIKI_PATH_013` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_013}\"\,\"torch_profiler_with_stack\":false\}` | [015-decode.cmd](content/items/artifacts/015-decode.cmd) (line 2) |
| `WIKI_PATH_014` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_014} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock` | [016-prefill.cmd](content/items/artifacts/016-prefill.cmd) (line 2) |
| `WIKI_PATH_015` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_015}\"\,\"torch_profiler_with_stack\":false\}` | [016-prefill.cmd](content/items/artifacts/016-prefill.cmd) (line 2) |
| `WIKI_PATH_016` | `MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_016} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${W` | [019-decode.cmd](content/items/artifacts/019-decode.cmd) (line 2) |
| `WIKI_PATH_017` | `6} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_017} ABRT_BT_DIR=${WIKI_PATH_018} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESH` | [019-decode.cmd](content/items/artifacts/019-decode.cmd) (line 2) |
| `WIKI_PATH_018` | `VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_017} ABRT_BT_DIR=${WIKI_PATH_018} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY` | [019-decode.cmd](content/items/artifacts/019-decode.cmd) (line 2) |
| `WIKI_PATH_019` | `VPD_D_A4W4_MIN_TOKENS=513 VPD_D_A4W4_QUANT=triton AITER_CONFIG_FMOE=${WIKI_PATH_019} VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576 VPD_STEPLOG_DIR=${WIKI` | [019-decode.cmd](content/items/artifacts/019-decode.cmd) (line 2) |
| `WIKI_PATH_020` | `_019} VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576 VPD_STEPLOG_DIR=${WIKI_PATH_020} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1 python3 -m infera.engine.v` | [019-decode.cmd](content/items/artifacts/019-decode.cmd) (line 2) |
| `WIKI_PATH_021` | `MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_021} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock` | [020-prefill.cmd](content/items/artifacts/020-prefill.cmd) (line 2) |
| `WIKI_PATH_022` | `ITY=1 VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576 VPD_STEPLOG_DIR=${WIKI_PATH_022} python3 -m infera.engine.vllm --discovery-backend etcd --etcd-endpoi` | [020-prefill.cmd](content/items/artifacts/020-prefill.cmd) (line 2) |
| `WIKI_PATH_023` | `_W_VENDOR = os.environ.get("WIKI_PATH_023", "")` | [033-p_smla_rope.py](content/items/artifacts/033-p_smla_rope.py) (line 53) |

## Limitations

The original arms predate the prefill dequantization correction. Startup allocation precedes that arithmetic, and the source states that the bug did not affect throughput numbers (LOG:128), so the a02 -> a03 serving result stands as adverse context.

A single-variable serving comparison after the prefill numerics correction is absent. The old a02 -> a03 pair is the only isolated serving test of the change and was adverse at C768; the C832 adoption (b04) also enlarged the UMBP pool.

The decode leg's AITER_CONFIG_FMOE table, tune/dmoe/a4map4096to2048s/tuned_fmoe.csv, was generated on cluster B with the source's make_dmoe_csv.py --act fp4 --map 4096=2048,512=256,8=2 and was not retained. The [K39 serving Handoff](../dsv41-k39-f05-serving/README.md) ships its CSV header and the three rows that the generator replaced ([decode-fmoe-a4map4096to2048s-rows.csv](../dsv41-k39-f05-serving/content/items/code/decode-fmoe-a4map4096to2048s-rows.csv), derived from Infera 0462ce11e) and describes how to rebuild the table from the engine image's merged aiter table.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [002-c15-pfp4pass.sh](content/items/artifacts/002-c15-pfp4pass.sh)
- [003-c2-pnograph.sh](content/items/artifacts/003-c2-pnograph.sh)
- [006-prefill.log.excerpt.txt](content/items/artifacts/006-prefill.log.excerpt.txt)
- [009-prefill.log.excerpt.txt](content/items/artifacts/009-prefill.log.excerpt.txt)
- [010-gsm8k.jsonl](content/items/artifacts/010-gsm8k.jsonl)
- [011-needle128k.jsonl](content/items/artifacts/011-needle128k.jsonl)
- [012-needle16k.jsonl](content/items/artifacts/012-needle16k.jsonl)
- [013-needle64k.jsonl](content/items/artifacts/013-needle64k.jsonl)
- [014-arm.sh](content/items/artifacts/014-arm.sh)
- [015-decode.cmd](content/items/artifacts/015-decode.cmd)
- [016-prefill.cmd](content/items/artifacts/016-prefill.cmd)
- [017-prefill.log.excerpt.txt](content/items/artifacts/017-prefill.log.excerpt.txt)
- [dsv41-k39-f05-serving/001-gsm8k.jsonl](../dsv41-k39-f05-serving/content/items/artifacts/001-gsm8k.jsonl)
- [019-decode.cmd](content/items/artifacts/019-decode.cmd)
- [020-prefill.cmd](content/items/artifacts/020-prefill.cmd)
- [021-prefill.log.excerpt.txt](content/items/artifacts/021-prefill.log.excerpt.txt)
- [dsv41-spf-lookahead-b020/016-p_spf.pth](../dsv41-spf-lookahead-b020/content/items/artifacts/016-p_spf.pth)
- [dsv41-spf-lookahead-b020/017-p_spf.py](../dsv41-spf-lookahead-b020/content/items/artifacts/017-p_spf.py)
- [dsv41-k39-f05-serving/034-p_moe_chunk2.pth](../dsv41-k39-f05-serving/content/items/artifacts/034-p_moe_chunk2.pth)
- [dsv41-k39-f05-serving/035-p_moe_chunk2.py](../dsv41-k39-f05-serving/content/items/artifacts/035-p_moe_chunk2.py)
- [dsv41-k39-f05-serving/036-p_fp8_combine.pth](../dsv41-k39-f05-serving/content/items/artifacts/036-p_fp8_combine.pth)
- [dsv41-k39-f05-serving/037-p_fp8_combine.py](../dsv41-k39-f05-serving/content/items/artifacts/037-p_fp8_combine.py)
- [dsv41-k39-f05-serving/038-p_fp4_passthrough.pth](../dsv41-k39-f05-serving/content/items/artifacts/038-p_fp4_passthrough.pth)
- [dsv41-k39-f05-serving/039-p_fp4_passthrough.py](../dsv41-k39-f05-serving/content/items/artifacts/039-p_fp4_passthrough.py)
- [dsv41-k39-f05-serving/040-mxfp4_quant_rt.pth](../dsv41-k39-f05-serving/content/items/artifacts/040-mxfp4_quant_rt.pth)
- [dsv41-k39-f05-serving/041-mxfp4_quant_rt.py](../dsv41-k39-f05-serving/content/items/artifacts/041-mxfp4_quant_rt.py)
- [dsv41-k39-f05-serving/042-p_smla_rope.pth](../dsv41-k39-f05-serving/content/items/artifacts/042-p_smla_rope.pth)
- [033-p_smla_rope.py](content/items/artifacts/033-p_smla_rope.py)
- [dsv41-k39-f05-serving/044-SOURCE.txt](../dsv41-k39-f05-serving/content/items/artifacts/044-SOURCE.txt)
- 035-sparse_mla.py: not shipped, unchanged upstream file. ROCm/aiter `b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7` (PR #7997 head), [aiter/ops/triton/attention/sparse_mla.py](https://github.com/ROCm/aiter/blob/b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7/aiter/ops/triton/attention/sparse_mla.py)
- 036-sparse_mla_fp8.py: not shipped, unchanged upstream file. ROCm/aiter `b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7` (PR #7997 head), [aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py](https://github.com/ROCm/aiter/blob/b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7/aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py)
- [dsv41-k39-f05-serving/047-d_a4w4_dispatch.pth](../dsv41-k39-f05-serving/content/items/artifacts/047-d_a4w4_dispatch.pth)
- [dsv41-k39-f05-serving/048-d_a4w4_dispatch.py](../dsv41-k39-f05-serving/content/items/artifacts/048-d_a4w4_dispatch.py)
- [dsv41-k39-f05-serving/049-d_topk_single.pth](../dsv41-k39-f05-serving/content/items/artifacts/049-d_topk_single.pth)
- [dsv41-k39-f05-serving/050-d_topk_single.py](../dsv41-k39-f05-serving/content/items/artifacts/050-d_topk_single.py)
- [dsv41-k39-f05-serving/051-d_smla_flydsl.pth](../dsv41-k39-f05-serving/content/items/artifacts/051-d_smla_flydsl.pth)
- [dsv41-k39-f05-serving/052-d_smla_flydsl.py](../dsv41-k39-f05-serving/content/items/artifacts/052-d_smla_flydsl.py)
- [dsv41-k39-f05-serving/053-SOURCE.txt](../dsv41-k39-f05-serving/content/items/artifacts/053-SOURCE.txt)
- 044-sparse_mla_decode_fp8_h64.py: not shipped, unchanged upstream file. ROCm/aiter `468965bd36ff68d9f5a9860c7fa9bf6d318be671` (PR #8366 head), [aiter/ops/flydsl/sparse_mla_decode_fp8_h64.py](https://github.com/ROCm/aiter/blob/468965bd36ff68d9f5a9860c7fa9bf6d318be671/aiter/ops/flydsl/sparse_mla_decode_fp8_h64.py)
- 045-sparse_mla_decode_fp8_h64.py: not shipped, unchanged upstream file. ROCm/aiter `468965bd36ff68d9f5a9860c7fa9bf6d318be671` (PR #8366 head), [aiter/ops/flydsl/kernels/sparse_mla_decode_fp8_h64.py](https://github.com/ROCm/aiter/blob/468965bd36ff68d9f5a9860c7fa9bf6d318be671/aiter/ops/flydsl/kernels/sparse_mla_decode_fp8_h64.py)
- [dsv41-k39-f05-serving/056-d_alloc_cushion.pth](../dsv41-k39-f05-serving/content/items/artifacts/056-d_alloc_cushion.pth)
- [dsv41-k39-f05-serving/057-d_alloc_cushion.py](../dsv41-k39-f05-serving/content/items/artifacts/057-d_alloc_cushion.py)
- [dsv41-decode-workspace-e06b/050-fp8_combine_g.pth](../dsv41-decode-workspace-e06b/content/items/artifacts/050-fp8_combine_g.pth)
- [dsv41-vllm-fp8-combine-collective/001-fp8_combine_g.py](../dsv41-vllm-fp8-combine-collective/content/items/artifacts/001-fp8_combine_g.py)
- [dsv41-k39-trace-step-replay/vpd_steplog.pth](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.pth)
- [dsv41-k39-trace-step-replay/vpd_steplog.py](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.py)
- [dsv41-decode-workspace-e06b/054-aux_prio.pth](../dsv41-decode-workspace-e06b/content/items/artifacts/054-aux_prio.pth)
- [dsv41-prefill-shared-expert-aux/002-aux_prio.py](../dsv41-prefill-shared-expert-aux/content/items/artifacts/002-aux_prio.py)
- [dsv41-uva-vmm-r14/001-uva_vmm.pth](../dsv41-uva-vmm-r14/content/items/artifacts/001-uva_vmm.pth)
- [dsv41-uva-vmm-r14/002-uva_vmm.py](../dsv41-uva-vmm-r14/content/items/artifacts/002-uva_vmm.py)
- [dsv41-decode-workspace-e06b/048-d_fp8_dispatch.pth](../dsv41-decode-workspace-e06b/content/items/artifacts/048-d_fp8_dispatch.pth)
- [dsv41-decode-workspace-e06b/049-d_fp8_dispatch.py](../dsv41-decode-workspace-e06b/content/items/artifacts/049-d_fp8_dispatch.py)
- [a02-c1-c768-prefill.cmd.txt](content/items/code/a02-c1-c768-prefill.cmd.txt)
- [a03-c2-c768-prefill.cmd.txt](content/items/code/a03-c2-c768-prefill.cmd.txt)
