# DeepSeek-V4.1 Flash original pd queue sweep

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:capacity` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `method:queue-analysis` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:d` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/queue-residence/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original deepseek-v4-1-flash experiment collection by llying.

## Run and environment

1P1D P DP2+TP1/D DP2+TP1 on 4 MI355X, serial PD launch, P/D GEM 0.9, kv-aware fix, unchanged configuration across five points. Actual engine-metric window3640s, nominal scored stage3600s.

Original run identities: `pd1p1d-c512-1123T0954`, `pd1p1d-c576-1123T1148`, `pd1p1d-c640-1123T0714`, `pd1p1d-c768-hyper-1121T1745`, `pd1p1d-c892-1123T0458`.

## Results

Five-point same-recipe sweep C512/576/640/768/892: score 413765/445346/471698/459183/400567 tok/s/GPU; P crossing counts 47878/51098/54553/54056/47111 over3640s (λ13.15/14.04/14.99/14.85/12.94/s). D per-rank running 162.4/187.3/201.7/210.5/151.3 vs Little closure 161.8/186.7/201.0/209.7/150.8 (<1%). P queue dominates C768 TTFT15.40/18.51 s; C892 local GPU prefix hit22% vs C51282.3%, host tier73.2% vs13.9%, recompute5.0% vs3.8%. D becomes underfed after P cache cliff.

Comparison: Concurrency sweep with identical stack, different load. Distinguish C384 configuration (concurrent dispatch, dmabuf) from the controlled serial sweep; retain it only for background, not causal comparison.

Validation: All five original run roots retain actual benchmark score exports, original command, server metric CSV and GSM8K/needle files; consult run-census. Original analysis derives mean stage decomposition and rank histogram aggregation, with D closure <1% and P1–6%.

### Retained output and validation examples

- [002-gsm8k.jsonl](content/items/artifacts/002-gsm8k.jsonl)
- [003-needle128k.jsonl](content/items/artifacts/003-needle128k.jsonl)
- [004-needle16k.jsonl](content/items/artifacts/004-needle16k.jsonl)
- [005-needle64k.jsonl](content/items/artifacts/005-needle64k.jsonl)
- [016-gsm8k.jsonl](content/items/artifacts/016-gsm8k.jsonl)
- [017-needle128k.jsonl](content/items/artifacts/017-needle128k.jsonl)
- [018-needle16k.jsonl](content/items/artifacts/018-needle16k.jsonl)
- [019-needle64k.jsonl](content/items/artifacts/019-needle64k.jsonl)
- [030-gsm8k.jsonl](content/items/artifacts/030-gsm8k.jsonl)
- [031-needle128k.jsonl](content/items/artifacts/031-needle128k.jsonl)
- [032-needle16k.jsonl](content/items/artifacts/032-needle16k.jsonl)
- [033-needle64k.jsonl](content/items/artifacts/033-needle64k.jsonl)
- [044-gsm8k.jsonl](content/items/artifacts/044-gsm8k.jsonl)
- [045-needle128k.jsonl](content/items/artifacts/045-needle128k.jsonl)
- [046-needle16k.jsonl](content/items/artifacts/046-needle16k.jsonl)
- [047-needle64k.jsonl](content/items/artifacts/047-needle64k.jsonl)
- [058-gsm8k.jsonl](content/items/artifacts/058-gsm8k.jsonl)
- [059-needle128k.jsonl](content/items/artifacts/059-needle128k.jsonl)

### Replayed vLLM queue observations


| C | P crossing req/s | P estimated / observed queue s | D estimated / observed running s |
| --- | ---: | ---: | ---: |
| 512 | 13.153 | 2.519 / 2.403 | 24.695 / 24.613 |
| 576 | 14.038 | 3.411 / 3.274 | 26.683 / 26.594 |
| 640 | 14.986 | 5.792 / 5.622 | 26.911 / 26.818 |
| 768 | 14.850 | 15.582 / 15.396 | 28.348 / 28.248 |
| 892 | 12.942 | 46.139 / 45.916 | 23.409 / 23.326 |

All five original 3640-second server export windows were replayed using the direct P and D rank metrics. The D closure residual is below 0.11 s at each point; the router mirror is excluded. The per-source prompt token shares and role-specific occupancy are retained in each JSON output.

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt)
- [009-runtime.env](content/items/artifacts/009-runtime.env)
- [011-decode.cmd](content/items/artifacts/011-decode.cmd)
- [013-prefill.cmd](content/items/artifacts/013-prefill.cmd)
- [020-benchmark_command.txt](content/items/artifacts/020-benchmark_command.txt)
- [023-runtime.env](content/items/artifacts/023-runtime.env)
- [025-decode.cmd](content/items/artifacts/025-decode.cmd)
- [027-prefill.cmd](content/items/artifacts/027-prefill.cmd)
- [034-benchmark_command.txt](content/items/artifacts/034-benchmark_command.txt)
- [037-runtime.env](content/items/artifacts/037-runtime.env)
- [039-decode.cmd](content/items/artifacts/039-decode.cmd)
- [041-prefill.cmd](content/items/artifacts/041-prefill.cmd)
- [048-benchmark_command.txt](content/items/artifacts/048-benchmark_command.txt)
- [051-runtime.env](content/items/artifacts/051-runtime.env)
- [053-decode.cmd](content/items/artifacts/053-decode.cmd)
- [055-prefill.cmd](content/items/artifacts/055-prefill.cmd)
- [062-benchmark_command.txt](content/items/artifacts/062-benchmark_command.txt)
- [065-runtime.env](content/items/artifacts/065-runtime.env)
- [067-decode.cmd](content/items/artifacts/067-decode.cmd)
- [069-prefill.cmd](content/items/artifacts/069-prefill.cmd)
- [072-compare_runs.py](content/items/artifacts/072-compare_runs.py)

### CPU replay


From this Handoff directory, run `sh content/replay/replay.sh`. It reuses the five retained server CSVs and explicit endpoint/rank mappings with the Wiki `vllm_metrics.py` tool.

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `${WIKI_PATH_001} profile --url http://192.0.2.1:28000 --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer ${WIKI_PATH_002} --concurrency 512 --benchmark-du` | [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `192.0.2.1:28000 --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer ${WIKI_PATH_002} --concurrency 512 --benchmark-duration 3600 --failed-request-threshold` | [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt) (line 1) |
| `WIKI_PATH_003` | `:30000/metrics http://192.0.2.1:30001/metrics --output-artifact-dir ${WIKI_PATH_003} --public-dataset semianalysis_cc_traces_weka_062126` | [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt) (line 1) |
| `WIKI_PATH_004` | `INFMAX_CONTAINER_WORKSPACE=${WIKI_PATH_004}` | [009-runtime.env](content/items/artifacts/009-runtime.env) (line 1) |
| `WIKI_PATH_005` | `RESULT_DIR=${WIKI_PATH_005}` | [009-runtime.env](content/items/artifacts/009-runtime.env) (line 14) |
| `WIKI_PATH_006` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_006}` | [009-runtime.env](content/items/artifacts/009-runtime.env) (line 16) |
| `WIKI_PATH_007` | `AIPERF_RUNTIME_DIR=${WIKI_PATH_007}` | [009-runtime.env](content/items/artifacts/009-runtime.env) (line 54) |
| `WIKI_PATH_008` | `HF_HOME=${WIKI_PATH_008}` | [009-runtime.env](content/items/artifacts/009-runtime.env) (line 55) |
| `WIKI_PATH_009` | `HF_HUB_CACHE=${WIKI_PATH_009}` | [009-runtime.env](content/items/artifacts/009-runtime.env) (line 56) |
| `WIKI_PATH_010` | `MPLCONFIGDIR=${WIKI_PATH_010}` | [009-runtime.env](content/items/artifacts/009-runtime.env) (line 57) |
| `WIKI_PATH_011` | `XDG_CACHE_HOME=${WIKI_PATH_011}` | [009-runtime.env](content/items/artifacts/009-runtime.env) (line 58) |
| `WIKI_PATH_012` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_012} INFERA_VLLM_DP_ENGINE_LB=1 python3 -m infera.engine.vllm --discovery-b` | [011-decode.cmd](content/items/artifacts/011-decode.cmd) (line 2) |
| `WIKI_PATH_018` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_018} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock py` | [013-prefill.cmd](content/items/artifacts/013-prefill.cmd) (line 2) |
| `WIKI_PATH_020` | `:30000/metrics http://192.0.2.1:30001/metrics --output-artifact-dir ${WIKI_PATH_020} --public-dataset semianalysis_cc_traces_weka_062126` | [020-benchmark_command.txt](content/items/artifacts/020-benchmark_command.txt) (line 1) |
| `WIKI_PATH_021` | `RESULT_DIR=${WIKI_PATH_021}` | [023-runtime.env](content/items/artifacts/023-runtime.env) (line 14) |
| `WIKI_PATH_022` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_022}` | [023-runtime.env](content/items/artifacts/023-runtime.env) (line 16) |
| `WIKI_PATH_023` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_023} INFERA_VLLM_DP_ENGINE_LB=1 python3 -m infera.engine.vllm --discovery-b` | [025-decode.cmd](content/items/artifacts/025-decode.cmd) (line 2) |
| `WIKI_PATH_025` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_025} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock py` | [027-prefill.cmd](content/items/artifacts/027-prefill.cmd) (line 2) |
| `WIKI_PATH_027` | `:30000/metrics http://192.0.2.1:30001/metrics --output-artifact-dir ${WIKI_PATH_027} --public-dataset semianalysis_cc_traces_weka_062126` | [034-benchmark_command.txt](content/items/artifacts/034-benchmark_command.txt) (line 1) |
| `WIKI_PATH_028` | `RESULT_DIR=${WIKI_PATH_028}` | [037-runtime.env](content/items/artifacts/037-runtime.env) (line 14) |
| `WIKI_PATH_029` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_029}` | [037-runtime.env](content/items/artifacts/037-runtime.env) (line 16) |
| `WIKI_PATH_030` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_030} INFERA_VLLM_DP_ENGINE_LB=1 python3 -m infera.engine.vllm --discovery-b` | [039-decode.cmd](content/items/artifacts/039-decode.cmd) (line 2) |
| `WIKI_PATH_032` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_032} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock py` | [041-prefill.cmd](content/items/artifacts/041-prefill.cmd) (line 2) |
| `WIKI_PATH_034` | `:30000/metrics http://192.0.2.1:30001/metrics --output-artifact-dir ${WIKI_PATH_034} --public-dataset semianalysis_cc_traces_weka_062126` | [048-benchmark_command.txt](content/items/artifacts/048-benchmark_command.txt) (line 1) |
| `WIKI_PATH_035` | `RESULT_DIR=${WIKI_PATH_035}` | [051-runtime.env](content/items/artifacts/051-runtime.env) (line 14) |
| `WIKI_PATH_036` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_036}` | [051-runtime.env](content/items/artifacts/051-runtime.env) (line 16) |
| `WIKI_PATH_037` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_037} INFERA_VLLM_DP_ENGINE_LB=1 python3 -m infera.engine.vllm --discovery-b` | [053-decode.cmd](content/items/artifacts/053-decode.cmd) (line 2) |
| `WIKI_PATH_039` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_039} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock py` | [055-prefill.cmd](content/items/artifacts/055-prefill.cmd) (line 2) |
| `WIKI_PATH_041` | `:30000/metrics http://192.0.2.1:30001/metrics --output-artifact-dir ${WIKI_PATH_041} --public-dataset semianalysis_cc_traces_weka_062126` | [062-benchmark_command.txt](content/items/artifacts/062-benchmark_command.txt) (line 1) |
| `WIKI_PATH_042` | `RESULT_DIR=${WIKI_PATH_042}` | [065-runtime.env](content/items/artifacts/065-runtime.env) (line 14) |
| `WIKI_PATH_043` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_043}` | [065-runtime.env](content/items/artifacts/065-runtime.env) (line 16) |
| `WIKI_PATH_044` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_044} INFERA_VLLM_DP_ENGINE_LB=1 python3 -m infera.engine.vllm --discovery-b` | [067-decode.cmd](content/items/artifacts/067-decode.cmd) (line 2) |
| `WIKI_PATH_046` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_046} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock py` | [069-prefill.cmd](content/items/artifacts/069-prefill.cmd) (line 2) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-ANALYSIS.zh-CN.md](content/items/artifacts/001-ANALYSIS.zh-CN.md)
- [002-gsm8k.jsonl](content/items/artifacts/002-gsm8k.jsonl)
- [003-needle128k.jsonl](content/items/artifacts/003-needle128k.jsonl)
- [004-needle16k.jsonl](content/items/artifacts/004-needle16k.jsonl)
- [005-needle64k.jsonl](content/items/artifacts/005-needle64k.jsonl)
- [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt)
- [007-profile_export_aiperf.json](content/items/artifacts/007-profile_export_aiperf.json)
- [009-runtime.env](content/items/artifacts/009-runtime.env)
- [010-server_metrics_export.csv](content/items/artifacts/010-server_metrics_export.csv)
- [011-decode.cmd](content/items/artifacts/011-decode.cmd)
- [012-decode.log.gz](content/items/artifacts/012-decode.log.gz)
- [013-prefill.cmd](content/items/artifacts/013-prefill.cmd)
- [014-prefill.log.gz](content/items/artifacts/014-prefill.log.gz)
- [015-smoke-golden.json](content/items/artifacts/015-smoke-golden.json)
- [016-gsm8k.jsonl](content/items/artifacts/016-gsm8k.jsonl)
- [017-needle128k.jsonl](content/items/artifacts/017-needle128k.jsonl)
- [018-needle16k.jsonl](content/items/artifacts/018-needle16k.jsonl)
- [019-needle64k.jsonl](content/items/artifacts/019-needle64k.jsonl)
- [020-benchmark_command.txt](content/items/artifacts/020-benchmark_command.txt)
- [021-profile_export_aiperf.json](content/items/artifacts/021-profile_export_aiperf.json)
- [023-runtime.env](content/items/artifacts/023-runtime.env)
- [024-server_metrics_export.csv](content/items/artifacts/024-server_metrics_export.csv)
- [025-decode.cmd](content/items/artifacts/025-decode.cmd)
- [026-decode.log.gz](content/items/artifacts/026-decode.log.gz)
- [027-prefill.cmd](content/items/artifacts/027-prefill.cmd)
- [028-prefill.log.gz](content/items/artifacts/028-prefill.log.gz)
- [029-smoke-golden.json](content/items/artifacts/029-smoke-golden.json)
- [030-gsm8k.jsonl](content/items/artifacts/030-gsm8k.jsonl)
- [031-needle128k.jsonl](content/items/artifacts/031-needle128k.jsonl)
- [032-needle16k.jsonl](content/items/artifacts/032-needle16k.jsonl)
- [033-needle64k.jsonl](content/items/artifacts/033-needle64k.jsonl)
- [034-benchmark_command.txt](content/items/artifacts/034-benchmark_command.txt)
- [035-profile_export_aiperf.json](content/items/artifacts/035-profile_export_aiperf.json)
- [037-runtime.env](content/items/artifacts/037-runtime.env)
- [038-server_metrics_export.csv](content/items/artifacts/038-server_metrics_export.csv)
- [039-decode.cmd](content/items/artifacts/039-decode.cmd)
- [040-decode.log.gz](content/items/artifacts/040-decode.log.gz)
- [041-prefill.cmd](content/items/artifacts/041-prefill.cmd)
- [042-prefill.log.gz](content/items/artifacts/042-prefill.log.gz)
- [043-smoke-golden.json](content/items/artifacts/043-smoke-golden.json)
- [044-gsm8k.jsonl](content/items/artifacts/044-gsm8k.jsonl)
- [045-needle128k.jsonl](content/items/artifacts/045-needle128k.jsonl)
- [046-needle16k.jsonl](content/items/artifacts/046-needle16k.jsonl)
- [047-needle64k.jsonl](content/items/artifacts/047-needle64k.jsonl)
- [048-benchmark_command.txt](content/items/artifacts/048-benchmark_command.txt)
- [049-profile_export_aiperf.json](content/items/artifacts/049-profile_export_aiperf.json)
- [051-runtime.env](content/items/artifacts/051-runtime.env)
- [052-server_metrics_export.csv](content/items/artifacts/052-server_metrics_export.csv)
- [053-decode.cmd](content/items/artifacts/053-decode.cmd)
- [054-decode.log.gz](content/items/artifacts/054-decode.log.gz)
- [055-prefill.cmd](content/items/artifacts/055-prefill.cmd)
- [056-prefill.log.gz](content/items/artifacts/056-prefill.log.gz)
- [057-smoke-golden.json](content/items/artifacts/057-smoke-golden.json)
- [058-gsm8k.jsonl](content/items/artifacts/058-gsm8k.jsonl)
- [059-needle128k.jsonl](content/items/artifacts/059-needle128k.jsonl)
- [060-needle16k.jsonl](content/items/artifacts/060-needle16k.jsonl)
- [061-needle64k.jsonl](content/items/artifacts/061-needle64k.jsonl)
- [062-benchmark_command.txt](content/items/artifacts/062-benchmark_command.txt)
- [063-profile_export_aiperf.json](content/items/artifacts/063-profile_export_aiperf.json)
- [065-runtime.env](content/items/artifacts/065-runtime.env)
- [066-server_metrics_export.csv](content/items/artifacts/066-server_metrics_export.csv)
- [067-decode.cmd](content/items/artifacts/067-decode.cmd)
- [068-decode.log.gz](content/items/artifacts/068-decode.log.gz)
- [069-prefill.cmd](content/items/artifacts/069-prefill.cmd)
- [070-prefill.log.gz](content/items/artifacts/070-prefill.log.gz)
- [071-smoke-golden.json](content/items/artifacts/071-smoke-golden.json)
- [072-compare_runs.py](content/items/artifacts/072-compare_runs.py)
- [Replay commands and actual observations](content/replay/replay.sh)
- [C512 observations](content/replay/c512-observations.json)
- [C576 observations](content/replay/c576-observations.json)
- [C640 observations](content/replay/c640-observations.json)
- [C768 observations](content/replay/c768-observations.json)
- [C892 observations](content/replay/c892-observations.json)
