# GLM-5.2 SGLang-main compact KV c136

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:sparse-mla` `main_propose:e2e` `method:kernel-forge` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 SGLang-main 22b626be16, MI355X P4D4 PP4 prefill, simulated AgentX K3 AL2.99 timing with real gate; 2026-12-08; fixed tk incumbent and only prefill sparse-MLA overlay.

Original run identities: `B0bestixpggdf-fp4idx-tk-c136-v174b`, `B0bestixpggdf-fp4idx-tk-smla-c136`, `B0bestixpggdf-fp4idx-tk-smla-gate`, `B0bestixpggdf-fp4idx-tk-smla-cold`, `D55-operator`.

## Results

D55 isolated 500k-prefix, 8192-token, 64-head, top-2048 sparse MLA: 6.19 GB original pool 5.85 ms versus compact pool 4.39 ms + 0.15 ms gather = 4.53 ms (-22.5%), maximum absolute difference 0.002. D59 same-node C136 serving: tk 57,953→smla 59,633 tok/s/GPU (+2.90%), prefill new tokens 20.1k→21.8k/s (+8.1%), queue 19.9→17.7, decode running 13.8→14.2 and generation 1003→1025 tok/s/rank.

Comparison: Same node D59 tk control and smla treatment. D55 single-op shape; second 4×131k reference check aborted and provides no qualified correctness or serving evidence.

Validation: D55 first shape BF16 rounding tolerance max difference 0.002; D58 gate GSM8K 96.9%, real acceptance 3.66, long-prefix 48/48, cold 66k 14.9 s, actual `gate/summary.txt` and `cold/summary.txt` retained. Same FP4 target baseline retains its existing quantization limitations.

### Retained output and validation examples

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
- [022-engine-config.env](content/items/artifacts/022-engine-config.env)
- [023-kfd_evictions.txt](content/items/artifacts/023-kfd_evictions.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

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
- [022-engine-config.env](content/items/artifacts/022-engine-config.env)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `source ${WIKI_PATH_001}` | [001-B0bestixpggdf-fp4idx-tk.env](content/items/artifacts/001-B0bestixpggdf-fp4idx-tk.env) (line 4) |
| `WIKI_PATH_002` | `_O=${WIKI_PATH_002}` | [001-B0bestixpggdf-fp4idx-tk.env](content/items/artifacts/001-B0bestixpggdf-fp4idx-tk.env) (line 5) |
| `WIKI_PATH_003` | `_N=${WIKI_PATH_003}` | [001-B0bestixpggdf-fp4idx-tk.env](content/items/artifacts/001-B0bestixpggdf-fp4idx-tk.env) (line 6) |
| `WIKI_PATH_004` | `source ${WIKI_PATH_004}` | [002-B0bestixpggdf-fp4idx-tk-smla.env](content/items/artifacts/002-B0bestixpggdf-fp4idx-tk-smla.env) (line 4) |
| `WIKI_PATH_005` | `export PREFILL_MOUNT_EXTRA="$PREFILL_MOUNT_EXTRA ${WIKI_PATH_005} ${WIKI_PATH_006}"` | [002-B0bestixpggdf-fp4idx-tk-smla.env](content/items/artifacts/002-B0bestixpggdf-fp4idx-tk-smla.env) (line 5) |
| `WIKI_PATH_006` | `export PREFILL_MOUNT_EXTRA="$PREFILL_MOUNT_EXTRA ${WIKI_PATH_005} ${WIKI_PATH_006}"` | [002-B0bestixpggdf-fp4idx-tk-smla.env](content/items/artifacts/002-B0bestixpggdf-fp4idx-tk-smla.env) (line 5) |
| `WIKI_PATH_007` | `W=${WIKI_PATH_007}` | [005-bench_sparse_mla_prefill.sh](content/items/artifacts/005-bench_sparse_mla_prefill.sh) (line 8) |
| `WIKI_PATH_008` | `K=$(mktemp -d ${WIKI_PATH_008}) && cp -a "$W/kit/." "$K/" && chmod -R a+rX "$K"   # node-local snapshot: kit edits never hit a running item` | [006-item_v2.sh](content/items/artifacts/006-item_v2.sh) (line 23) |
| `WIKI_PATH_010` | `-d "{\"output_dir\": \"${WIKI_PATH_010}\", \"num_steps\": ${PROFILE_STEPS:-10}, \"activities\": ${PROFILE_ACTIVITIES:-[\"GPU\"]}, \"with_stack\": ${PROFILE` | [006-item_v2.sh](content/items/artifacts/006-item_v2.sh) (line 99) |
| `WIKI_PATH_011` | `MODEL=${WIKI_PATH_011}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 4) |
| `WIKI_PATH_012` | `WORK_DIR=${WIKI_PATH_012}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 7) |
| `WIKI_PATH_013` | `PREFILL_ENV_EXTRA=MC_CUSTOM_TOPO_JSON=${WIKI_PATH_013} SGLANG_USE_GLUON_DSA_PREFILL_LOGITS=1\ SGLANG_GLM_DENSE_FP8=1` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 32) |
| `WIKI_PATH_014` | `DECODE_ENV_EXTRA=MC_CUSTOM_TOPO_JSON=${WIKI_PATH_014} SGLANG_DSA_TOPK_TRITON=1\ SGLANG_USE_ROCM700A=0\ SGLANG_HIP_DP_FUSED_PAD_GATHER=1\ SGLANG_HIP_DP_MASK` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 33) |
| `WIKI_PATH_015` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_015} ${WIKI_PATH_016} ${WIKI_PATH_017}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 34) |
| `WIKI_PATH_016` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_015} ${WIKI_PATH_016} ${WIKI_PATH_017}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 34) |
| `WIKI_PATH_017` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_015} ${WIKI_PATH_016} ${WIKI_PATH_017}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 34) |
| `WIKI_PATH_018` | `PREFILL_MOUNT_EXTRA=${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_019` | `PREFILL_MOUNT_EXTRA=${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_020` | `PREFILL_MOUNT_EXTRA=${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_021` | `FILL_MOUNT_EXTRA=${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_022` | `${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_023` | `${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027} ${` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_024` | `${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027} ${WIKI_PATH_028}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_025` | `${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027} ${WIKI_PATH_028}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_026` | `${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027} ${WIKI_PATH_028}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_027` | `${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027} ${WIKI_PATH_028}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_028` | `${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027} ${WIKI_PATH_028}` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 35) |
| `WIKI_PATH_029` | `DECODE_MOUNT_EXTRA=${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_030` | `DECODE_MOUNT_EXTRA=${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_031` | `DECODE_MOUNT_EXTRA=${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_032` | `CODE_MOUNT_EXTRA=${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_033` | `${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_034` | `${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_035` | `${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_036` | `${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_037` | `${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${WIKI_PATH_041} ${` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_038` | `${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${WIKI_PATH_041} ${WIKI_PATH_019} ${` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_039` | `${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${WIKI_PATH_041} ${WIKI_PATH_019} ${WIKI_PATH_020} ${` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_040` | `${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${WIKI_PATH_041} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_041` | `${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${WIKI_PATH_041} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${` | [010-engine-config.env](content/items/artifacts/010-engine-config.env) (line 36) |
| `WIKI_PATH_042` | `INFMAX_CONTAINER_WORKSPACE=${WIKI_PATH_042}` | [011-runtime.env](content/items/artifacts/011-runtime.env) (line 1) |
| `WIKI_PATH_043` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_043}` | [011-runtime.env](content/items/artifacts/011-runtime.env) (line 44) |
| `WIKI_PATH_044` | `AIPERF_RUNTIME_DIR=${WIKI_PATH_044}` | [011-runtime.env](content/items/artifacts/011-runtime.env) (line 45) |
| `WIKI_PATH_045` | `AIPERF_DATASET_MMAP_CACHE_DIR=${WIKI_PATH_045}` | [011-runtime.env](content/items/artifacts/011-runtime.env) (line 46) |
| `WIKI_PATH_046` | `MPLCONFIGDIR=${WIKI_PATH_046}` | [011-runtime.env](content/items/artifacts/011-runtime.env) (line 47) |
| `WIKI_PATH_047` | `HF_HOME=${WIKI_PATH_047}` | [011-runtime.env](content/items/artifacts/011-runtime.env) (line 48) |
| `WIKI_PATH_048` | `UV_PYTHON_INSTALL_DIR=${WIKI_PATH_048}` | [011-runtime.env](content/items/artifacts/011-runtime.env) (line 49) |
| `WIKI_PATH_049` | `UV_CONSTRAINT=${WIKI_PATH_049}` | [011-runtime.env](content/items/artifacts/011-runtime.env) (line 50) |
| `WIKI_PATH_050` | `XDG_CACHE_HOME=${WIKI_PATH_050}` | [011-runtime.env](content/items/artifacts/011-runtime.env) (line 51) |
| `WIKI_PATH_051` | `XDG_CONFIG_HOME=${WIKI_PATH_051}` | [011-runtime.env](content/items/artifacts/011-runtime.env) (line 52) |
| `WIKI_PATH_052` | `${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027} ${WIKI_PATH_052} ${WIKI_PATH_053} ${WIKI_PATH_006}` | [015-engine-config.env](content/items/artifacts/015-engine-config.env) (line 35) |
| `WIKI_PATH_053` | `${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027} ${WIKI_PATH_052} ${WIKI_PATH_053} ${WIKI_PATH_006}` | [015-engine-config.env](content/items/artifacts/015-engine-config.env) (line 35) |
| `WIKI_PATH_054` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_054}` | [016-runtime.env](content/items/artifacts/016-runtime.env) (line 44) |
| `WIKI_PATH_055` | `UV_CONSTRAINT=${WIKI_PATH_055}` | [016-runtime.env](content/items/artifacts/016-runtime.env) (line 50) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Standalone smla-bench only retained in aggregate `results/summary.txt`; no full per-request AgentX or actual trace. Original config, scoring summary, gate/cold output, bench code and historical intervention diff are present.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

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
- [022-engine-config.env](content/items/artifacts/022-engine-config.env)
- [023-kfd_evictions.txt](content/items/artifacts/023-kfd_evictions.txt)
