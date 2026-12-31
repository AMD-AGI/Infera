# GLM-5.2 SGLang-main compact KV gather for prefill sparse MLA at C136

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:sparse-mla` `main_propose:e2e` `method:kernel-forge` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Measure compact KV gather plus sparse attention and the observed C136 service effect.

## Run and environment

GLM-5.2 SGLang-main 22b626be16, MI355X P4D4 PP4 prefill, simulated AgentX K3 AL 2.99 timing with real gate; 2026-12-08; fixed tk incumbent and only prefill sparse-MLA overlay.

Original run identities: `B0bestixpggdf-fp4idx-tk-c136-v174b`, `B0bestixpggdf-fp4idx-tk-smla-c136`, `B0bestixpggdf-fp4idx-tk-smla-gate`, `B0bestixpggdf-fp4idx-tk-smla-cold`, `D55-operator`.

## Results

D55 isolated 500k-prefix, 8192-token, 64-head, top-2048 sparse MLA: 6.19 GB original pool 5.85 ms versus compact pool 4.39 ms + 0.15 ms gather = 4.53 ms (-22.5%), maximum absolute difference 0.002. D59 same-node C136 serving: tk 57,953→smla 59,633 tok/s/GPU (+2.90%), prefill new tokens 20.1k→21.8k/s (+8.1%), queue 19.9→17.7, decode running 13.8→14.2 and generation 1003→1025 tok/s/rank.

Comparison: Same node D59 tk control and smla treatment. D55 single-op shape; second 4×131k reference check aborted and provides no qualified correctness or serving evidence.

Validation: D55 first shape BF16 rounding tolerance max difference 0.002; D58 gate GSM8K 96.9%, real acceptance 3.66, long-prefix 48/48, cold 66k 14.9 s, actual `gate/summary.txt` and `cold/summary.txt` retained. Same FP4 target baseline retains its existing quantization limitations.

### Retained output and validation examples

The gate summary 018-summary.txt records the smoke result, the GSM8K return code and the real acceptance. Its GSM8K line stops inside lm-eval's task configuration, before the score, because the source's item_v2.sh keeps only the first 300 characters of that output (006-item_v2.sh, line 69). The GSM8K score of 96.9% is in the RUNLOG D58 excerpt [026-RUNLOG.md.excerpt.txt](content/items/artifacts/026-RUNLOG.md.excerpt.txt).

- [007-summary.txt](content/items/artifacts/007-summary.txt)
- [008-summary.txt](content/items/artifacts/008-summary.txt)
- [010-engine-config.env](content/items/artifacts/010-engine-config.env)
- [011-runtime.env](content/items/artifacts/011-runtime.env)
- [012-kfd_evictions.txt](content/items/artifacts/012-kfd_evictions.txt)
- [013-summary.txt](content/items/artifacts/013-summary.txt)
- [015-engine-config.env](content/items/artifacts/015-engine-config.env)
- [016-runtime.env](content/items/artifacts/016-runtime.env)
- [017-kfd_evictions.txt](content/items/artifacts/017-kfd_evictions.txt)
- [018-summary.txt](content/items/artifacts/018-summary.txt)
- [019-engine-config.env](content/items/artifacts/019-engine-config.env)
- [020-kfd_evictions.txt](content/items/artifacts/020-kfd_evictions.txt)
- [021-summary.txt](content/items/artifacts/021-summary.txt)
- [023-kfd_evictions.txt](content/items/artifacts/023-kfd_evictions.txt)

## Reproduction

Use 500k prefix, 8,192 tokens, 64 heads and top-2,048 for the operator. Include the gather cost. Compare tk and smla on the same node and check the separate native and cold-prefix gates.

The cold-prefix gate (021-summary.txt) ran [024-cold.sh](content/items/artifacts/024-cold.sh), which calls [025-cold_prefix.py](content/items/artifacts/025-cold_prefix.py), from 006-item_v2.sh (kind `cold`): a sequential pass and then a four-way pass, each sending 3 lengths x 8 needles (about 16k, 66k and 130k tokens) through the router, 24/24 per pass. The other kit files that 006-item_v2.sh calls (kit/env.sh and engine/common.sh, up.sh, worker.sh, down.sh, smoke.sh, smoke.py, eval.sh, agentx/agentx.sh and agentx/summarize.py), its helper scripts, its site settings and the engine image are rebuilt as [glm-sglmain-host-pool-cgroup-correctness](../glm-sglmain-host-pool-cgroup-correctness/README.md) describes (Reproduction). Apart from the smla arm's two prefill files, both arms mounted the SGLang overlays of the tk arm of [glm-sglmain-fp4-prefill-row-stride](../glm-sglmain-fp4-prefill-row-stride/README.md), whose Reproduction section rebuilds them; the Infera wrapper overlay that both mounted is not retained.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-B0bestixpggdf-fp4idx-tk.env](content/items/artifacts/001-B0bestixpggdf-fp4idx-tk.env)
- [002-B0bestixpggdf-fp4idx-tk-smla.env](content/items/artifacts/002-B0bestixpggdf-fp4idx-tk-smla.env)
- [003-sglang-smla-ragged-prefill-on-22b626be16.diff](content/items/artifacts/003-sglang-smla-ragged-prefill-on-22b626be16.diff)
- [004-bench_sparse_mla_prefill.py](content/items/artifacts/004-bench_sparse_mla_prefill.py)
- [005-bench_sparse_mla_prefill.sh](content/items/artifacts/005-bench_sparse_mla_prefill.sh)
- [006-item_v2.sh](content/items/artifacts/006-item_v2.sh)
- [010-engine-config.env](content/items/artifacts/010-engine-config.env)
- [011-runtime.env](content/items/artifacts/011-runtime.env)
- [015-engine-config.env](content/items/artifacts/015-engine-config.env)
- [016-runtime.env](content/items/artifacts/016-runtime.env)
- [019-engine-config.env](content/items/artifacts/019-engine-config.env)
- [024-cold.sh](content/items/artifacts/024-cold.sh)
- [025-cold_prefix.py](content/items/artifacts/025-cold_prefix.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `source ${WIKI_PATH_001}` | [001-B0bestixpggdf-fp4idx-tk.env](content/items/artifacts/001-B0bestixpggdf-fp4idx-tk.env) (line 4) |
| `WIKI_PATH_002` | `_O=${WIKI_PATH_002}` | [001-B0bestixpggdf-fp4idx-tk.env](content/items/artifacts/001-B0bestixpggdf-fp4idx-tk.env) (line 5) |
| `WIKI_PATH_003` | `_N=${WIKI_PATH_003}` | [001-B0bestixpggdf-fp4idx-tk.env](content/items/artifacts/001-B0bestixpggdf-fp4idx-tk.env) (line 6) |
| `WIKI_PATH_004` | `source ${WIKI_PATH_004}` | [002-B0bestixpggdf-fp4idx-tk-smla.env](content/items/artifacts/002-B0bestixpggdf-fp4idx-tk-smla.env) (line 4) |
| `WIKI_PATH_005` | `export PREFILL_MOUNT_EXTRA="$PREFILL_MOUNT_EXTRA ${WIKI_PATH_005} ${WIKI_PATH_006}"` | [002-B0bestixpggdf-fp4idx-tk-smla.env](content/items/artifacts/002-B0bestixpggdf-fp4idx-tk-smla.env) (line 5) |
| `WIKI_PATH_006` | `export PREFILL_MOUNT_EXTRA="$PREFILL_MOUNT_EXTRA ${WIKI_PATH_005} ${WIKI_PATH_006}"` | [002-B0bestixpggdf-fp4idx-tk-smla.env](content/items/artifacts/002-B0bestixpggdf-fp4idx-tk-smla.env) (line 5) |
| `WIKI_PATH_007` | `W=${WIKI_PATH_007}` | [005-bench_sparse_mla_prefill.sh](content/items/artifacts/005-bench_sparse_mla_prefill.sh) (line 8) |
| `WIKI_PATH_011` | `MODEL=${WIKI_PATH_011}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 4) |
| `WIKI_PATH_012` | `WORK_DIR=${WIKI_PATH_012}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 7) |
| `WIKI_PATH_013` | `PREFILL_ENV_EXTRA=MC_CUSTOM_TOPO_JSON=${WIKI_PATH_013} SGLANG_USE_GLUON_DSA_PREFILL_LOGITS=1\ SGLANG_GLM_DENSE_FP8=1` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 32) |
| `WIKI_PATH_014` | `DECODE_ENV_EXTRA=MC_CUSTOM_TOPO_JSON=${WIKI_PATH_014} SGLANG_DSA_TOPK_TRITON=1\ SGLANG_USE_ROCM700A=0\ SGLANG_HIP_DP_FUSED` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 33) |
| `WIKI_PATH_015` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_015} ${WIKI_PATH_016} ${WIKI_PATH_017}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 34) |
| `WIKI_PATH_016` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_015} ${WIKI_PATH_016} ${WIKI_PATH_017}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 34) |
| `WIKI_PATH_017` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_015} ${WIKI_PATH_016} ${WIKI_PATH_017}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 34) |
| `WIKI_PATH_018` | `PREFILL_MOUNT_EXTRA=${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_019` | `PREFILL_MOUNT_EXTRA=${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_020` | `PREFILL_MOUNT_EXTRA=${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_021` | `FILL_MOUNT_EXTRA=${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_022` | `${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_023` | `${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_024` | `${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027} ${WIKI_PATH_028}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_025` | `${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027} ${WIKI_PATH_028}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_026` | `${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027} ${WIKI_PATH_028}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_027` | `${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027} ${WIKI_PATH_028}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_028` | `${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027} ${WIKI_PATH_028}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_029` | `DECODE_MOUNT_EXTRA=${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_030` | `DECODE_MOUNT_EXTRA=${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_031` | `DECODE_MOUNT_EXTRA=${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_032` | `CODE_MOUNT_EXTRA=${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_033` | `${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_034` | `${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_035` | `${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_036` | `${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_037` | `${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${WIKI_PATH_041}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_038` | `${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${WIKI_PATH_041} ${WIKI_PATH_019}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_039` | `${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${WIKI_PATH_041} ${WIKI_PATH_019} ${WIKI_PATH_020}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_040` | `${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${WIKI_PATH_041} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_041` | `${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${WIKI_PATH_041} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_042` | `INFMAX_CONTAINER_WORKSPACE=${WIKI_PATH_042}` | [011-runtime.env](content/items/artifacts/011-runtime.env) (line 1) |
| `WIKI_PATH_043` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_043}` | [011-runtime.env](content/items/artifacts/011-runtime.env) (line 44) |
| `WIKI_PATH_044` | `AIPERF_RUNTIME_DIR=${WIKI_PATH_044}` | [011-runtime.env](content/items/artifacts/011-runtime.env) (line 45) |
| `WIKI_PATH_045` | `AIPERF_DATASET_MMAP_CACHE_DIR=${WIKI_PATH_045}` | [011-runtime.env](content/items/artifacts/011-runtime.env) (line 46) |
| `WIKI_PATH_046` | `MPLCONFIGDIR=${WIKI_PATH_046}` | [011-runtime.env](content/items/artifacts/011-runtime.env) (line 47) |
| `WIKI_PATH_047` | `HF_HOME=${WIKI_PATH_047}` | [011-runtime.env](content/items/artifacts/011-runtime.env) (line 48) |
| `WIKI_PATH_048` | `UV_PYTHON_INSTALL_DIR=${WIKI_PATH_048}` | [011-runtime.env](content/items/artifacts/011-runtime.env) (line 49) |
| `WIKI_PATH_050` | `XDG_CACHE_HOME=${WIKI_PATH_050}` | [011-runtime.env](content/items/artifacts/011-runtime.env) (line 51) |
| `WIKI_PATH_051` | `XDG_CONFIG_HOME=${WIKI_PATH_051}` | [011-runtime.env](content/items/artifacts/011-runtime.env) (line 52) |
| `WIKI_PATH_052` | `${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027} ${WIKI_PATH_052} ${WIKI_PATH_053} ${WIKI_PATH_006}` | [015-engine-config.env](content/items/artifacts/015-engine-config.env) (line 35) |
| `WIKI_PATH_053` | `${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027} ${WIKI_PATH_052} ${WIKI_PATH_053} ${WIKI_PATH_006}` | [015-engine-config.env](content/items/artifacts/015-engine-config.env) (line 35) |
| `WIKI_PATH_054` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_054}` | [016-runtime.env](content/items/artifacts/016-runtime.env) (line 44) |

## Limitations

The D55 operator timing and D59 deployment cover different costs. Compare the total compact path to the original pool.

The standalone smla bench is recorded only in the aggregate `results/summary.txt`; 007-summary.txt keeps its cited lines (bench 1023-1033, both C136 scores, gate and cold-prefix results) and the rest of that campaign log is withheld. No full per-request AgentX or actual trace. Original config, scoring summary, gate/cold output, bench code and historical intervention diff are present.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-B0bestixpggdf-fp4idx-tk.env](content/items/artifacts/001-B0bestixpggdf-fp4idx-tk.env)
- [002-B0bestixpggdf-fp4idx-tk-smla.env](content/items/artifacts/002-B0bestixpggdf-fp4idx-tk-smla.env)
- [003-sglang-smla-ragged-prefill-on-22b626be16.diff](content/items/artifacts/003-sglang-smla-ragged-prefill-on-22b626be16.diff)
- [004-bench_sparse_mla_prefill.py](content/items/artifacts/004-bench_sparse_mla_prefill.py)
- [005-bench_sparse_mla_prefill.sh](content/items/artifacts/005-bench_sparse_mla_prefill.sh)
- [006-item_v2.sh](content/items/artifacts/006-item_v2.sh)
- [007-summary.txt](content/items/artifacts/007-summary.txt)
- [008-summary.txt](content/items/artifacts/008-summary.txt)
- [010-engine-config.env](content/items/artifacts/010-engine-config.env)
- [011-runtime.env](content/items/artifacts/011-runtime.env)
- [012-kfd_evictions.txt](content/items/artifacts/012-kfd_evictions.txt)
- [013-summary.txt](content/items/artifacts/013-summary.txt)
- [015-engine-config.env](content/items/artifacts/015-engine-config.env)
- [016-runtime.env](content/items/artifacts/016-runtime.env)
- [017-kfd_evictions.txt](content/items/artifacts/017-kfd_evictions.txt)
- [018-summary.txt](content/items/artifacts/018-summary.txt)
- [019-engine-config.env](content/items/artifacts/019-engine-config.env)
- [020-kfd_evictions.txt](content/items/artifacts/020-kfd_evictions.txt)
- [021-summary.txt](content/items/artifacts/021-summary.txt)
- [023-kfd_evictions.txt](content/items/artifacts/023-kfd_evictions.txt)
- [024-cold.sh](content/items/artifacts/024-cold.sh)
- [025-cold_prefix.py](content/items/artifacts/025-cold_prefix.py)
- [026-RUNLOG.md.excerpt.txt](content/items/artifacts/026-RUNLOG.md.excerpt.txt) (RUNLOG D58 gate clause)
