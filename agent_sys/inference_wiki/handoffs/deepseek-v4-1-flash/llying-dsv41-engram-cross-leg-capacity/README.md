# DeepSeek-V4.1 Flash engram cross leg capacity

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:capacity` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `method:host-memory` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:d` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original deepseek-v4-1-flash experiment collection by llying.

## Run and environment

1P1D P/D DP2+TP1, four MI355X, same node and C1152; UMBP800GB h02/h03 controlled sharing change. h04 demonstrates additional host pool capacity, but no isolated throughput gain attributable to sharing.

Original run identities: `h02-a08b-xleg800-c1152`, `h03-a05-base-c1152`, `h04-a08-xleg1000-rep-c1152`.

## Results

Same UMBP800GB C1152 h02 vs h03: D attached the two 94.42GiB immutable P tables instead of creating duplicate allocation. Original telemetry modal GTT on first enumerated GPU 945/946 GiB (h02 3331 samples) vs1134/1135 GiB (h03 3327 samples), measured about189GiB relief. Score820,621 (author report; raw score rounding 820,622) vs829,392, so no throughput benefit claimed. h04 shared table +1000GB pool GTT1132 GiB (3343 samples), score831,215 near h03 baseline; capacity/robustness scope only.

Comparison: h02 shared with same pool vs h03 nonshared warm reference; h04 larger pool corroborates resource headroom. Time drift invalidated earlier +1.2/+0.6 throughput comparison; no throughput ranking.

Validation: Raw h02/h03 GSM8K196/200 each, needles each32/32 at16k/64k/128k, score error_summary empty. Unit20/20 on true table size2x94.42GiB, CPU/GPU readback, create-attach restart, no import leak observed on amdgpu6.16.13. h02 source actual P creates both, D attach0.3s and checkpoint compares each (64rows×2params), no fallback. h04 raw GSM8K195/200, needles pass and historical invalid request entry; resource result isolated from score.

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

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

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

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `${WIKI_PATH_001} profile --url http://192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer ${WIKI_PATH_002} --concurrency 1152 --benchmark-d` | [007-benchmark_command.txt](content/items/artifacts/007-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `192.0.2.1:28700 --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer ${WIKI_PATH_002} --concurrency 1152 --benchmark-duration 3600 --failed-request-threshol` | [007-benchmark_command.txt](content/items/artifacts/007-benchmark_command.txt) (line 1) |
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
| `WIKI_PATH_014` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [012-arm.sh](content/items/artifacts/012-arm.sh) (line 11) |
| `WIKI_PATH_015` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_014}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_015} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [012-arm.sh](content/items/artifacts/012-arm.sh) (line 11) |
| `WIKI_PATH_016` | ` MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_016} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIK` | [019-decode.cmd](content/items/artifacts/019-decode.cmd) (line 2) |
| `WIKI_PATH_017` | `6} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_017} ABRT_BT_DIR=${WIKI_PATH_018} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOL` | [019-decode.cmd](content/items/artifacts/019-decode.cmd) (line 2) |
| `WIKI_PATH_018` | ` VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_017} ABRT_BT_DIR=${WIKI_PATH_018} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY=1` | [019-decode.cmd](content/items/artifacts/019-decode.cmd) (line 2) |
| `WIKI_PATH_019` | `VPD_D_A4W4_MIN_TOKENS=513 VPD_D_A4W4_QUANT=triton AITER_CONFIG_FMOE=${WIKI_PATH_019} VPD_ENGRAM_XLEG=auto VPD_ENGRAM_XLEG_DIR=/dev/shm/vpd_engram_xleg/h02-` | [019-decode.cmd](content/items/artifacts/019-decode.cmd) (line 2) |
| `WIKI_PATH_025` | ` MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_025} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock VL` | [022-prefill.cmd](content/items/artifacts/022-prefill.cmd) (line 2) |
| `WIKI_PATH_029` | `:31300/metrics http://192.0.2.1:31301/metrics --output-artifact-dir ${WIKI_PATH_029} --public-dataset semianalysis_cc_traces_weka_062126` | [030-benchmark_command.txt](content/items/artifacts/030-benchmark_command.txt) (line 1) |
| `WIKI_PATH_030` | `RESULT_DIR=${WIKI_PATH_030}` | [033-runtime.env](content/items/artifacts/033-runtime.env) (line 14) |
| `WIKI_PATH_031` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_031}` | [033-runtime.env](content/items/artifacts/033-runtime.env) (line 16) |
| `WIKI_PATH_032` | `# arm ${WIKI_PATH_032}` | [035-arm.sh](content/items/artifacts/035-arm.sh) (line 1) |
| `WIKI_PATH_033` | `source ${WIKI_PATH_033}` | [035-arm.sh](content/items/artifacts/035-arm.sh) (line 12) |
| `WIKI_PATH_034` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_034}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_035} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [035-arm.sh](content/items/artifacts/035-arm.sh) (line 22) |
| `WIKI_PATH_035` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_034}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_035} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [035-arm.sh](content/items/artifacts/035-arm.sh) (line 22) |
| `WIKI_PATH_036` | ` MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_036} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIK` | [042-decode.cmd](content/items/artifacts/042-decode.cmd) (line 2) |
| `WIKI_PATH_037` | `6} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_037} ABRT_BT_DIR=${WIKI_PATH_038} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOL` | [042-decode.cmd](content/items/artifacts/042-decode.cmd) (line 2) |
| `WIKI_PATH_038` | ` VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_037} ABRT_BT_DIR=${WIKI_PATH_038} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY=1` | [042-decode.cmd](content/items/artifacts/042-decode.cmd) (line 2) |
| `WIKI_PATH_041` | ` MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_041} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock VL` | [045-prefill.cmd](content/items/artifacts/045-prefill.cmd) (line 2) |
| `WIKI_PATH_043` | `:31300/metrics http://192.0.2.1:31301/metrics --output-artifact-dir ${WIKI_PATH_043} --public-dataset semianalysis_cc_traces_weka_062126` | [053-benchmark_command.txt](content/items/artifacts/053-benchmark_command.txt) (line 1) |
| `WIKI_PATH_044` | `RESULT_DIR=${WIKI_PATH_044}` | [056-runtime.env](content/items/artifacts/056-runtime.env) (line 14) |
| `WIKI_PATH_045` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_045}` | [056-runtime.env](content/items/artifacts/056-runtime.env) (line 16) |
| `WIKI_PATH_046` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_046}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_047} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [058-arm.sh](content/items/artifacts/058-arm.sh) (line 24) |
| `WIKI_PATH_047` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_046}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_047} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [058-arm.sh](content/items/artifacts/058-arm.sh) (line 24) |
| `WIKI_PATH_048` | ` MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_048} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIK` | [065-decode.cmd](content/items/artifacts/065-decode.cmd) (line 2) |
| `WIKI_PATH_049` | `8} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_049} ABRT_BT_DIR=${WIKI_PATH_050} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOL` | [065-decode.cmd](content/items/artifacts/065-decode.cmd) (line 2) |
| `WIKI_PATH_050` | ` VLLM_ROCM_ENGRAM_HIP_VMM=1 LD_PRELOAD=${WIKI_PATH_049} ABRT_BT_DIR=${WIKI_PATH_050} VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY=1` | [065-decode.cmd](content/items/artifacts/065-decode.cmd) (line 2) |
| `WIKI_PATH_052` | ` MC_IB_TIMEOUT=18 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_052} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock VL` | [068-prefill.cmd](content/items/artifacts/068-prefill.cmd) (line 2) |

## Limitations

Actual h02/h03 capacity-controlled measurements, optionally h04 as successful larger host-tier allocation; report neutral score explicitly as scope limit and omit complete negative arms.

- Original GPU standalone unit output not in branch; measured live allocation/attach, host telemetry, actual commands and quality files retained.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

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
