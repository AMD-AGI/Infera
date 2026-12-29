# DeepSeek-V4.1 Flash vLLM Engram tables shared across prefill and decode

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:capacity` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:host-memory` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:d` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Check whether decode workers can attach the prefill Engram tables without allocating their own copies.

## Run and environment

1P1D P/D DP2+TP1, four MI355X, same node and C1152; UMBP 800GB h02/h03 controlled sharing change. h04 demonstrates additional host pool capacity, but no isolated throughput gain attributable to sharing. The AgentX timing used simulated acceptance 2.43.

Original run identities: `h02-a08b-xleg800-c1152`, `h03-a05-base-c1152`, `h04-a08-xleg1000-rep-c1152`.

## Results

Same UMBP 800GB C1152 h02 vs h03: D attached the two 94.42GiB immutable P tables instead of creating duplicate allocation. Original telemetry modal GTT on first enumerated GPU 945/946 GiB (h02 3331 samples) vs 1134/1135 GiB (h03 3327 samples), measured about 189GiB relief. Score 820,621 (author report; raw score rounding 820,622) vs 829,392, so no throughput benefit claimed. h04 shared table +1000GB pool GTT 1132 GiB (3343 samples), score 831,215 near h03 baseline; capacity/robustness scope only.

Comparison: h02 shared with same pool vs h03 nonshared warm reference; h04 larger pool corroborates resource headroom. Time drift invalidated earlier +1.2/+0.6 throughput comparison; no throughput ranking.

Validation: Raw h02/h03 GSM8K 196/200 each, needles each 32/32 at 16k/64k/128k, score error_summary empty. Unit 20/20 on true table size 2x94.42GiB, CPU/GPU readback, create-attach restart, no import leak observed on amdgpu 6.16.13. h02 source actual P creates both, D attach 0.3s and checkpoint compares each (64rows×2params), no fallback. h04 raw GSM8K 195/200, needles pass and historical invalid request entry; resource result isolated from score.

### Retained output and validation examples

- [003-gsm8k.jsonl](content/items/artifacts/003-gsm8k.jsonl)
- [004-needle128k.jsonl](content/items/artifacts/004-needle128k.jsonl)
- [005-needle16k.jsonl](content/items/artifacts/005-needle16k.jsonl)
- [006-needle64k.jsonl](content/items/artifacts/006-needle64k.jsonl)
- [013-compare.txt](content/items/artifacts/013-compare.txt)
- [016-steplog.txt](content/items/artifacts/016-steplog.txt)
- [026-gsm8k.jsonl](content/items/artifacts/026-gsm8k.jsonl)
- [027-needle128k.jsonl](content/items/artifacts/027-needle128k.jsonl)
- [028-needle16k.jsonl](content/items/artifacts/028-needle16k.jsonl)
- [029-needle64k.jsonl](content/items/artifacts/029-needle64k.jsonl)
- [036-compare.txt](content/items/artifacts/036-compare.txt)
- [039-steplog.txt](content/items/artifacts/039-steplog.txt)
- [049-gsm8k.jsonl](content/items/artifacts/049-gsm8k.jsonl)
- [050-needle128k.jsonl](content/items/artifacts/050-needle128k.jsonl)
- [051-needle16k.jsonl](content/items/artifacts/051-needle16k.jsonl)
- [052-needle64k.jsonl](content/items/artifacts/052-needle64k.jsonl)
- [059-compare.txt](content/items/artifacts/059-compare.txt)
- [062-steplog.txt](content/items/artifacts/062-steplog.txt)

## Reproduction

Compare h02 and h03 with the 800 GB host pool fixed. Check both table attach messages, checkpoint row comparisons and modal GTT on the same GPU ordinal. Treat h04 as a separate pool size.

The retained commands also switch on the source's runtime overlay modules. Each `.pth` file imports its module when Python starts, and the module patches vLLM only when the command sets its switch (`VPD_*`, `AUX_STREAM_PRIORITY` or `VLLM_UVA_VMM`). The source launcher mounted each `.py` and `.pth` pair into the engine's site-packages. The retained pairs are the source revision's files, committed before these runs and unchanged since; the engine logs name each active module. Only the private fallback vendor path in p_smla_rope.py is replaced by an alias. p_smla_rope.py and d_smla_flydsl.py load the vendored aiter#7997 and aiter#8366 kernel files. Those four files are unchanged upstream files and are not shipped: the file lists below give their ROCm/aiter commit and path. To rebuild the vendor directories, fetch them into `instr/vendor/aiter7997-b7c8a1cc/` and `instr/vendor/aiter8366-468965bd/` under the same paths. Their SOURCE.txt records are retained.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-engram_xleg.pth](content/items/artifacts/001-engram_xleg.pth)
- [002-engram_xleg.py](content/items/artifacts/002-engram_xleg.py)
- [007-benchmark_command.txt](content/items/artifacts/007-benchmark_command.txt)
- [010-runtime.env](content/items/artifacts/010-runtime.env)
- [012-arm.sh](content/items/artifacts/012-arm.sh)
- [018-arm.sh](content/items/artifacts/018-arm.sh)
- [019-decode.cmd](content/items/artifacts/019-decode.cmd)
- [022-prefill.cmd](content/items/artifacts/022-prefill.cmd)
- [030-benchmark_command.txt](content/items/artifacts/030-benchmark_command.txt)
- [033-runtime.env](content/items/artifacts/033-runtime.env)
- [035-arm.sh](content/items/artifacts/035-arm.sh)
- [041-arm.sh](content/items/artifacts/041-arm.sh)
- [042-decode.cmd](content/items/artifacts/042-decode.cmd)
- [045-prefill.cmd](content/items/artifacts/045-prefill.cmd)
- [053-benchmark_command.txt](content/items/artifacts/053-benchmark_command.txt)
- [056-runtime.env](content/items/artifacts/056-runtime.env)
- [058-arm.sh](content/items/artifacts/058-arm.sh)
- [064-arm.sh](content/items/artifacts/064-arm.sh)
- [065-decode.cmd](content/items/artifacts/065-decode.cmd)
- [068-prefill.cmd](content/items/artifacts/068-prefill.cmd)
- [072-engram_xleg_test.py](content/items/artifacts/072-engram_xleg_test.py)
- [073-engram_xleg_test.sh](content/items/artifacts/073-engram_xleg_test.sh)
- [074-p_spf.pth](content/items/artifacts/074-p_spf.pth)
- [075-p_spf.py](content/items/artifacts/075-p_spf.py)
- [076-p_moe_chunk2.pth](content/items/artifacts/076-p_moe_chunk2.pth)
- [077-p_moe_chunk2.py](content/items/artifacts/077-p_moe_chunk2.py)
- [078-p_fp8_combine.pth](content/items/artifacts/078-p_fp8_combine.pth)
- [079-p_fp8_combine.py](content/items/artifacts/079-p_fp8_combine.py)
- [080-p_fp4_passthrough.pth](content/items/artifacts/080-p_fp4_passthrough.pth)
- [081-p_fp4_passthrough.py](content/items/artifacts/081-p_fp4_passthrough.py)
- [082-mxfp4_quant_rt.pth](content/items/artifacts/082-mxfp4_quant_rt.pth)
- [083-mxfp4_quant_rt.py](content/items/artifacts/083-mxfp4_quant_rt.py)
- [084-p_smla_rope.pth](content/items/artifacts/084-p_smla_rope.pth)
- [085-p_smla_rope.py](content/items/artifacts/085-p_smla_rope.py)
- [086-SOURCE.txt](content/items/artifacts/086-SOURCE.txt)
- 087-sparse_mla.py: not shipped, unchanged upstream file. ROCm/aiter `b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7` (PR #7997 head), [aiter/ops/triton/attention/sparse_mla.py](https://github.com/ROCm/aiter/blob/b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7/aiter/ops/triton/attention/sparse_mla.py)
- 088-sparse_mla_fp8.py: not shipped, unchanged upstream file. ROCm/aiter `b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7` (PR #7997 head), [aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py](https://github.com/ROCm/aiter/blob/b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7/aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py)
- [089-d_a4w4_dispatch.pth](content/items/artifacts/089-d_a4w4_dispatch.pth)
- [090-d_a4w4_dispatch.py](content/items/artifacts/090-d_a4w4_dispatch.py)
- [091-d_topk_single.pth](content/items/artifacts/091-d_topk_single.pth)
- [092-d_topk_single.py](content/items/artifacts/092-d_topk_single.py)
- [093-d_smla_flydsl.pth](content/items/artifacts/093-d_smla_flydsl.pth)
- [094-d_smla_flydsl.py](content/items/artifacts/094-d_smla_flydsl.py)
- [095-SOURCE.txt](content/items/artifacts/095-SOURCE.txt)
- 096-sparse_mla_decode_fp8_h64.py: not shipped, unchanged upstream file. ROCm/aiter `468965bd36ff68d9f5a9860c7fa9bf6d318be671` (PR #8366 head), [aiter/ops/flydsl/sparse_mla_decode_fp8_h64.py](https://github.com/ROCm/aiter/blob/468965bd36ff68d9f5a9860c7fa9bf6d318be671/aiter/ops/flydsl/sparse_mla_decode_fp8_h64.py)
- 097-sparse_mla_decode_fp8_h64.py: not shipped, unchanged upstream file. ROCm/aiter `468965bd36ff68d9f5a9860c7fa9bf6d318be671` (PR #8366 head), [aiter/ops/flydsl/kernels/sparse_mla_decode_fp8_h64.py](https://github.com/ROCm/aiter/blob/468965bd36ff68d9f5a9860c7fa9bf6d318be671/aiter/ops/flydsl/kernels/sparse_mla_decode_fp8_h64.py)
- [098-d_alloc_cushion.pth](content/items/artifacts/098-d_alloc_cushion.pth)
- [099-d_alloc_cushion.py](content/items/artifacts/099-d_alloc_cushion.py)
- [100-fp8_combine_g.pth](content/items/artifacts/100-fp8_combine_g.pth)
- [101-fp8_combine_g.py](content/items/artifacts/101-fp8_combine_g.py)
- [102-vpd_steplog.pth](content/items/artifacts/102-vpd_steplog.pth)
- [103-vpd_steplog.py](content/items/artifacts/103-vpd_steplog.py)
- [104-aux_prio.pth](content/items/artifacts/104-aux_prio.pth)
- [105-aux_prio.py](content/items/artifacts/105-aux_prio.py)
- [106-uva_vmm.pth](content/items/artifacts/106-uva_vmm.pth)
- [107-uva_vmm.py](content/items/artifacts/107-uva_vmm.py)
- [108-p_replay_count.pth](content/items/artifacts/108-p_replay_count.pth)
- [109-p_replay_count.py](content/items/artifacts/109-p_replay_count.py)
- [110-umbp_xfer_timing.pth](content/items/artifacts/110-umbp_xfer_timing.pth)
- [111-umbp_xfer_timing.py](content/items/artifacts/111-umbp_xfer_timing.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `${WIKI_PATH_001} profile --url http://192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4` | [007-benchmark_command.txt](content/items/artifacts/007-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `MODEL=${WIKI_PATH_002}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 2) |
| `WIKI_PATH_003` | `:31300/metrics http://192.0.2.1:31301/metrics --output-artifact-dir ${WIKI_PATH_003} --public-dataset semianalysis_cc_traces_weka_062126` | [007-benchmark_command.txt](content/items/artifacts/007-benchmark_command.txt) (line 1) |
| `WIKI_PATH_004` | `INFMAX_CONTAINER_WORKSPACE=${WIKI_PATH_004}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 1) |
| `WIKI_PATH_005` | `RESULT_DIR=${WIKI_PATH_005}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 14) |
| `WIKI_PATH_006` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_006}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 16) |
| `WIKI_PATH_007` | `AIPERF_RUNTIME_DIR=${WIKI_PATH_007}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 54) |
| `WIKI_PATH_008` | `HF_HOME=${WIKI_PATH_008}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 55) |
| `WIKI_PATH_009` | `HF_HUB_CACHE=${WIKI_PATH_009}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 56) |
| `WIKI_PATH_010` | `MPLCONFIGDIR=${WIKI_PATH_010}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 57) |
| `WIKI_PATH_011` | `XDG_CACHE_HOME=${WIKI_PATH_011}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 58) |
| `WIKI_PATH_012` | `# arm ${WIKI_PATH_012}` | [012-arm.sh](content/items/artifacts/012-arm.sh) (line 1) |
| `WIKI_PATH_013` | `source ${WIKI_PATH_013}` | [012-arm.sh](content/items/artifacts/012-arm.sh) (line 6) |
| `WIKI_PATH_014` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015} VPD_STEPLOG_FLUSH_S=0 VP` | [012-arm.sh](content/items/artifacts/012-arm.sh) (line 11) |
| `WIKI_PATH_015` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [012-arm.sh](content/items/artifacts/012-arm.sh) (line 11) |
| `WIKI_PATH_016` | `MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_016} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${W` | [019-decode.cmd](content/items/artifacts/019-decode.cmd) (line 2) |
| `WIKI_PATH_017` | `6} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_017} ABRT_BT_DIR=${WIKI_PATH_018} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESH` | [019-decode.cmd](content/items/artifacts/019-decode.cmd) (line 2) |
| `WIKI_PATH_018` | `VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_017} ABRT_BT_DIR=${WIKI_PATH_018} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY` | [019-decode.cmd](content/items/artifacts/019-decode.cmd) (line 2) |
| `WIKI_PATH_019` | `VPD_D_A4W4_MIN_TOKENS=513 VPD_D_A4W4_QUANT=triton AITER_CONFIG_FMOE=${WIKI_PATH_019} VPD_ENGRAM_XLEG=auto VPD_ENGRAM_XLEG_DIR=/dev/shm/vpd_engram_xleg/h0` | [019-decode.cmd](content/items/artifacts/019-decode.cmd) (line 2) |
| `WIKI_PATH_025` | `MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_025} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock` | [022-prefill.cmd](content/items/artifacts/022-prefill.cmd) (line 2) |
| `WIKI_PATH_029` | `:31300/metrics http://192.0.2.1:31301/metrics --output-artifact-dir ${WIKI_PATH_029} --public-dataset semianalysis_cc_traces_weka_062126` | [030-benchmark_command.txt](content/items/artifacts/030-benchmark_command.txt) (line 1) |
| `WIKI_PATH_030` | `RESULT_DIR=${WIKI_PATH_030}` | [033-runtime.env](content/items/artifacts/033-runtime.env) (line 14) |
| `WIKI_PATH_031` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_031}` | [033-runtime.env](content/items/artifacts/033-runtime.env) (line 16) |
| `WIKI_PATH_032` | `# arm ${WIKI_PATH_032}` | [035-arm.sh](content/items/artifacts/035-arm.sh) (line 1) |
| `WIKI_PATH_033` | `source ${WIKI_PATH_033}` | [035-arm.sh](content/items/artifacts/035-arm.sh) (line 12) |
| `WIKI_PATH_034` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_034}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_035} VPD_STEPLOG_FLUSH_S=0 VP` | [035-arm.sh](content/items/artifacts/035-arm.sh) (line 22) |
| `WIKI_PATH_035` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_034}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_035} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [035-arm.sh](content/items/artifacts/035-arm.sh) (line 22) |
| `WIKI_PATH_036` | `MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_036} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${W` | [042-decode.cmd](content/items/artifacts/042-decode.cmd) (line 2) |
| `WIKI_PATH_037` | `6} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_037} ABRT_BT_DIR=${WIKI_PATH_038} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESH` | [042-decode.cmd](content/items/artifacts/042-decode.cmd) (line 2) |
| `WIKI_PATH_038` | `VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_037} ABRT_BT_DIR=${WIKI_PATH_038} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY` | [042-decode.cmd](content/items/artifacts/042-decode.cmd) (line 2) |
| `WIKI_PATH_041` | `MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_041} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock` | [045-prefill.cmd](content/items/artifacts/045-prefill.cmd) (line 2) |
| `WIKI_PATH_043` | `:31300/metrics http://192.0.2.1:31301/metrics --output-artifact-dir ${WIKI_PATH_043} --public-dataset semianalysis_cc_traces_weka_062126` | [053-benchmark_command.txt](content/items/artifacts/053-benchmark_command.txt) (line 1) |
| `WIKI_PATH_044` | `RESULT_DIR=${WIKI_PATH_044}` | [056-runtime.env](content/items/artifacts/056-runtime.env) (line 14) |
| `WIKI_PATH_045` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_045}` | [056-runtime.env](content/items/artifacts/056-runtime.env) (line 16) |
| `WIKI_PATH_046` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_046}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_047} VPD_STEPLOG_FLUSH_S=0 VP` | [058-arm.sh](content/items/artifacts/058-arm.sh) (line 24) |
| `WIKI_PATH_047` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_046}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_047} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [058-arm.sh](content/items/artifacts/058-arm.sh) (line 24) |
| `WIKI_PATH_048` | `MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_048} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${W` | [065-decode.cmd](content/items/artifacts/065-decode.cmd) (line 2) |
| `WIKI_PATH_049` | `8} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_049} ABRT_BT_DIR=${WIKI_PATH_050} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESH` | [065-decode.cmd](content/items/artifacts/065-decode.cmd) (line 2) |
| `WIKI_PATH_050` | `VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_049} ABRT_BT_DIR=${WIKI_PATH_050} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY` | [065-decode.cmd](content/items/artifacts/065-decode.cmd) (line 2) |
| `WIKI_PATH_052` | `MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_052} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock` | [068-prefill.cmd](content/items/artifacts/068-prefill.cmd) (line 2) |
| `WIKI_PATH_054` | `_W_VENDOR = os.environ.get("WIKI_PATH_054", "")` | [085-p_smla_rope.py](content/items/artifacts/085-p_smla_rope.py) (line 53) |

## Limitations

The follow-up baseline changed the throughput ordering. The measured relief is approximately 189 GiB of host-backed allocation.

Original GPU standalone unit output not in the source records; measured live allocation/attach, host telemetry, actual commands and quality files retained.

The decode leg's AITER_CONFIG_FMOE table, tune/dmoe/a4map4096to2048s/tuned_fmoe.csv, was generated on cluster B with make_dmoe_csv.py --act fp4 --map 4096=2048,512=256,8=2 (LOG-CLUSTER-B-1202.zh-CN.md:54) and is not in the source tree. Generator at the pinned revision: 0462ce11e53aa923bf0ff7bae19e6c140f1f1f34:contributor/vllm-1p1d-dsv41-cluster-b-20261129/scripts/make_dmoe_csv.py:68275b5370aa4169c2379266d5ae47ca84f4cd362f9e08f8877155868fa30869. A table of the same name generated on cluster A (1,178,144 bytes, not verified identical): 0462ce11e53aa923bf0ff7bae19e6c140f1f1f34:contributor/vllm-1p1d-dsv41-cluster-a-20261202/w/tune/dmoe/a4map4096to2048s/tuned_fmoe.csv:44061dcb3c9e2417cd6fc8424ffc572ed2d6f54cd36002ec93d2b76401b65514.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-engram_xleg.pth](content/items/artifacts/001-engram_xleg.pth)
- [002-engram_xleg.py](content/items/artifacts/002-engram_xleg.py)
- [003-gsm8k.jsonl](content/items/artifacts/003-gsm8k.jsonl)
- [004-needle128k.jsonl](content/items/artifacts/004-needle128k.jsonl)
- [005-needle16k.jsonl](content/items/artifacts/005-needle16k.jsonl)
- [006-needle64k.jsonl](content/items/artifacts/006-needle64k.jsonl)
- [007-benchmark_command.txt](content/items/artifacts/007-benchmark_command.txt)
- [008-profile_export_aiperf.json](content/items/artifacts/008-profile_export_aiperf.json)
- [010-runtime.env](content/items/artifacts/010-runtime.env)
- [011-server_metrics_export.csv](content/items/artifacts/011-server_metrics_export.csv)
- [012-arm.sh](content/items/artifacts/012-arm.sh)
- [013-compare.txt](content/items/artifacts/013-compare.txt)
- [014-kfd-evictions.txt](content/items/artifacts/014-kfd-evictions.txt)
- [015-slow-steps.txt](content/items/artifacts/015-slow-steps.txt)
- [016-steplog.txt](content/items/artifacts/016-steplog.txt)
- [017-umbp-avail.txt](content/items/artifacts/017-umbp-avail.txt)
- [018-arm.sh](content/items/artifacts/018-arm.sh)
- [019-decode.cmd](content/items/artifacts/019-decode.cmd)
- [020-decode.log.gz](content/items/artifacts/020-decode.log.gz)
- [021-host-telemetry.txt.gz](content/items/artifacts/021-host-telemetry.txt.gz)
- [022-prefill.cmd](content/items/artifacts/022-prefill.cmd)
- [023-prefill.log.gz](content/items/artifacts/023-prefill.log.gz)
- [024-smoke-golden.json](content/items/artifacts/024-smoke-golden.json)
- [025-tcp-counters.txt.gz](content/items/artifacts/025-tcp-counters.txt.gz)
- [026-gsm8k.jsonl](content/items/artifacts/026-gsm8k.jsonl)
- [027-needle128k.jsonl](content/items/artifacts/027-needle128k.jsonl)
- [028-needle16k.jsonl](content/items/artifacts/028-needle16k.jsonl)
- [029-needle64k.jsonl](content/items/artifacts/029-needle64k.jsonl)
- [030-benchmark_command.txt](content/items/artifacts/030-benchmark_command.txt)
- [031-profile_export_aiperf.json](content/items/artifacts/031-profile_export_aiperf.json)
- [033-runtime.env](content/items/artifacts/033-runtime.env)
- [034-server_metrics_export.csv](content/items/artifacts/034-server_metrics_export.csv)
- [035-arm.sh](content/items/artifacts/035-arm.sh)
- [036-compare.txt](content/items/artifacts/036-compare.txt)
- [037-kfd-evictions.txt](content/items/artifacts/037-kfd-evictions.txt)
- [038-slow-steps.txt](content/items/artifacts/038-slow-steps.txt)
- [039-steplog.txt](content/items/artifacts/039-steplog.txt)
- [040-umbp-avail.txt](content/items/artifacts/040-umbp-avail.txt)
- [041-arm.sh](content/items/artifacts/041-arm.sh)
- [042-decode.cmd](content/items/artifacts/042-decode.cmd)
- [043-decode.log.gz](content/items/artifacts/043-decode.log.gz)
- [044-host-telemetry.txt.gz](content/items/artifacts/044-host-telemetry.txt.gz)
- [045-prefill.cmd](content/items/artifacts/045-prefill.cmd)
- [046-prefill.log.gz](content/items/artifacts/046-prefill.log.gz)
- [047-smoke-golden.json](content/items/artifacts/047-smoke-golden.json)
- [048-tcp-counters.txt.gz](content/items/artifacts/048-tcp-counters.txt.gz)
- [049-gsm8k.jsonl](content/items/artifacts/049-gsm8k.jsonl)
- [050-needle128k.jsonl](content/items/artifacts/050-needle128k.jsonl)
- [051-needle16k.jsonl](content/items/artifacts/051-needle16k.jsonl)
- [052-needle64k.jsonl](content/items/artifacts/052-needle64k.jsonl)
- [053-benchmark_command.txt](content/items/artifacts/053-benchmark_command.txt)
- [054-profile_export_aiperf.json](content/items/artifacts/054-profile_export_aiperf.json)
- [056-runtime.env](content/items/artifacts/056-runtime.env)
- [057-server_metrics_export.csv](content/items/artifacts/057-server_metrics_export.csv)
- [058-arm.sh](content/items/artifacts/058-arm.sh)
- [059-compare.txt](content/items/artifacts/059-compare.txt)
- [060-kfd-evictions.txt](content/items/artifacts/060-kfd-evictions.txt)
- [061-slow-steps.txt](content/items/artifacts/061-slow-steps.txt)
- [062-steplog.txt](content/items/artifacts/062-steplog.txt)
- [063-umbp-avail.txt](content/items/artifacts/063-umbp-avail.txt)
- [064-arm.sh](content/items/artifacts/064-arm.sh)
- [065-decode.cmd](content/items/artifacts/065-decode.cmd)
- [066-decode.log.gz](content/items/artifacts/066-decode.log.gz)
- [067-host-telemetry.txt.gz](content/items/artifacts/067-host-telemetry.txt.gz)
- [068-prefill.cmd](content/items/artifacts/068-prefill.cmd)
- [069-prefill.log.gz](content/items/artifacts/069-prefill.log.gz)
- [070-smoke-golden.json](content/items/artifacts/070-smoke-golden.json)
- [071-tcp-counters.txt.gz](content/items/artifacts/071-tcp-counters.txt.gz)
- [072-engram_xleg_test.py](content/items/artifacts/072-engram_xleg_test.py)
- [073-engram_xleg_test.sh](content/items/artifacts/073-engram_xleg_test.sh)
- [074-p_spf.pth](content/items/artifacts/074-p_spf.pth)
- [075-p_spf.py](content/items/artifacts/075-p_spf.py)
- [076-p_moe_chunk2.pth](content/items/artifacts/076-p_moe_chunk2.pth)
- [077-p_moe_chunk2.py](content/items/artifacts/077-p_moe_chunk2.py)
- [078-p_fp8_combine.pth](content/items/artifacts/078-p_fp8_combine.pth)
- [079-p_fp8_combine.py](content/items/artifacts/079-p_fp8_combine.py)
- [080-p_fp4_passthrough.pth](content/items/artifacts/080-p_fp4_passthrough.pth)
- [081-p_fp4_passthrough.py](content/items/artifacts/081-p_fp4_passthrough.py)
- [082-mxfp4_quant_rt.pth](content/items/artifacts/082-mxfp4_quant_rt.pth)
- [083-mxfp4_quant_rt.py](content/items/artifacts/083-mxfp4_quant_rt.py)
- [084-p_smla_rope.pth](content/items/artifacts/084-p_smla_rope.pth)
- [085-p_smla_rope.py](content/items/artifacts/085-p_smla_rope.py)
- [086-SOURCE.txt](content/items/artifacts/086-SOURCE.txt)
- 087-sparse_mla.py: not shipped, unchanged upstream file. ROCm/aiter `b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7` (PR #7997 head), [aiter/ops/triton/attention/sparse_mla.py](https://github.com/ROCm/aiter/blob/b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7/aiter/ops/triton/attention/sparse_mla.py)
- 088-sparse_mla_fp8.py: not shipped, unchanged upstream file. ROCm/aiter `b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7` (PR #7997 head), [aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py](https://github.com/ROCm/aiter/blob/b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7/aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py)
- [089-d_a4w4_dispatch.pth](content/items/artifacts/089-d_a4w4_dispatch.pth)
- [090-d_a4w4_dispatch.py](content/items/artifacts/090-d_a4w4_dispatch.py)
- [091-d_topk_single.pth](content/items/artifacts/091-d_topk_single.pth)
- [092-d_topk_single.py](content/items/artifacts/092-d_topk_single.py)
- [093-d_smla_flydsl.pth](content/items/artifacts/093-d_smla_flydsl.pth)
- [094-d_smla_flydsl.py](content/items/artifacts/094-d_smla_flydsl.py)
- [095-SOURCE.txt](content/items/artifacts/095-SOURCE.txt)
- 096-sparse_mla_decode_fp8_h64.py: not shipped, unchanged upstream file. ROCm/aiter `468965bd36ff68d9f5a9860c7fa9bf6d318be671` (PR #8366 head), [aiter/ops/flydsl/sparse_mla_decode_fp8_h64.py](https://github.com/ROCm/aiter/blob/468965bd36ff68d9f5a9860c7fa9bf6d318be671/aiter/ops/flydsl/sparse_mla_decode_fp8_h64.py)
- 097-sparse_mla_decode_fp8_h64.py: not shipped, unchanged upstream file. ROCm/aiter `468965bd36ff68d9f5a9860c7fa9bf6d318be671` (PR #8366 head), [aiter/ops/flydsl/kernels/sparse_mla_decode_fp8_h64.py](https://github.com/ROCm/aiter/blob/468965bd36ff68d9f5a9860c7fa9bf6d318be671/aiter/ops/flydsl/kernels/sparse_mla_decode_fp8_h64.py)
- [098-d_alloc_cushion.pth](content/items/artifacts/098-d_alloc_cushion.pth)
- [099-d_alloc_cushion.py](content/items/artifacts/099-d_alloc_cushion.py)
- [100-fp8_combine_g.pth](content/items/artifacts/100-fp8_combine_g.pth)
- [101-fp8_combine_g.py](content/items/artifacts/101-fp8_combine_g.py)
- [102-vpd_steplog.pth](content/items/artifacts/102-vpd_steplog.pth)
- [103-vpd_steplog.py](content/items/artifacts/103-vpd_steplog.py)
- [104-aux_prio.pth](content/items/artifacts/104-aux_prio.pth)
- [105-aux_prio.py](content/items/artifacts/105-aux_prio.py)
- [106-uva_vmm.pth](content/items/artifacts/106-uva_vmm.pth)
- [107-uva_vmm.py](content/items/artifacts/107-uva_vmm.py)
- [108-p_replay_count.pth](content/items/artifacts/108-p_replay_count.pth)
- [109-p_replay_count.py](content/items/artifacts/109-p_replay_count.py)
- [110-umbp_xfer_timing.pth](content/items/artifacts/110-umbp_xfer_timing.pth)
- [111-umbp_xfer_timing.py](content/items/artifacts/111-umbp_xfer_timing.py)
