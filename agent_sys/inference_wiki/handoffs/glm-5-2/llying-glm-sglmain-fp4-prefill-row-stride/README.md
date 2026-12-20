# GLM-5.2 SGLang-main FP4 prefill row stride

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:dsa-indexer` `main-kernel:top-k` `main_propose:e2e` `method:kernel-forge` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 SGLang-main 22b626be16, MI355X P4D4 PP4/DPA4, AgentX C136 simulated acceptance, FP4 target indexer + FP8 draft, previously adopted fp4idx stack. Dec 7-8, 2026.

Original run identities: `B0bestixpggdf-fp4idx-c136`, `B0bestixpggdf-fp4idx-c136-rep`, `B0bestixpggdf-fp4idx-tk-c136`, `B0bestixpggdf-fp4idx-tk-c136-rep`, `B0bestixpggdf-fp4idx-tk-gate`, `B0bestixpggdf-fp4idx-tk-cold`, `fp4topk-bench`.

## Results

Same-node C136 two baseline scores 57,107/57,657 and aligned-row scores 59,336/59,166 (means 57,382 vs 59,251, +3.26%). Prefill new-token rate 20.7k→21.9k/s; queue 20.2→15.5. Independent one-GPU 8192-row probes on FP4, old vs aligned stride, top-k ms 3.2724→1.0949 (65,537 prefix), 10.9793→3.4505 (262,145), 27.9328→8.7535 (655,361), matching logits.

Comparison: Two fp4idx and two fp4idx-tk runs on same node; only alignment overlay differs. Operator test uses same FP4 numerical values/reference inputs; no comparison of absolute FP4 vs FP8 model quality.

Validation: Direct operator report `results/fp4topk-bench/summary.txt` rc0: fix_logits_equal=True all four shapes; FP4 recall unchanged vs same FP4 baseline; row set agreement 0.9998–0.9999 (ties). Historical gate GSM8K 97.0%, real acceptance 3.62, long-prefix 48/48. FP4 baseline still had documented synthetic FP4-vs-FP8 recall deficit; this shape-preserving padding fix does not validate FP4 precision itself.

### Retained output and validation examples

- [007-summary.txt](content/items/artifacts/007-summary.txt)
- [009-engine-config.env](content/items/artifacts/009-engine-config.env)
- [010-runtime.env](content/items/artifacts/010-runtime.env)
- [011-kfd_evictions.txt](content/items/artifacts/011-kfd_evictions.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [014-engine-config.env](content/items/artifacts/014-engine-config.env)
- [015-runtime.env](content/items/artifacts/015-runtime.env)
- [016-kfd_evictions.txt](content/items/artifacts/016-kfd_evictions.txt)
- [017-summary.txt](content/items/artifacts/017-summary.txt)
- [019-engine-config.env](content/items/artifacts/019-engine-config.env)
- [020-runtime.env](content/items/artifacts/020-runtime.env)
- [021-kfd_evictions.txt](content/items/artifacts/021-kfd_evictions.txt)
- [022-summary.txt](content/items/artifacts/022-summary.txt)
- [024-engine-config.env](content/items/artifacts/024-engine-config.env)
- [025-runtime.env](content/items/artifacts/025-runtime.env)
- [026-kfd_evictions.txt](content/items/artifacts/026-kfd_evictions.txt)
- [027-summary.txt](content/items/artifacts/027-summary.txt)
- [028-engine-config.env](content/items/artifacts/028-engine-config.env)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-B0bestixpggdf-fp4idx.env](content/items/artifacts/001-B0bestixpggdf-fp4idx.env)
- [002-B0bestixpggdf-fp4idx-tk.env](content/items/artifacts/002-B0bestixpggdf-fp4idx-tk.env)
- [003-sglang-fp4idx-tk-on-fp4idx.diff](content/items/artifacts/003-sglang-fp4idx-tk-on-fp4idx.diff)
- [004-bench_fp4_prefill_topk.py](content/items/artifacts/004-bench_fp4_prefill_topk.py)
- [005-bench_fp4_prefill_topk.sh](content/items/artifacts/005-bench_fp4_prefill_topk.sh)
- [006-item_v2.sh](content/items/artifacts/006-item_v2.sh)
- [009-engine-config.env](content/items/artifacts/009-engine-config.env)
- [010-runtime.env](content/items/artifacts/010-runtime.env)
- [014-engine-config.env](content/items/artifacts/014-engine-config.env)
- [015-runtime.env](content/items/artifacts/015-runtime.env)
- [019-engine-config.env](content/items/artifacts/019-engine-config.env)
- [020-runtime.env](content/items/artifacts/020-runtime.env)
- [024-engine-config.env](content/items/artifacts/024-engine-config.env)
- [025-runtime.env](content/items/artifacts/025-runtime.env)
- [028-engine-config.env](content/items/artifacts/028-engine-config.env)
- [031-engine-config.env](content/items/artifacts/031-engine-config.env)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `source ${WIKI_PATH_001}` | [001-B0bestixpggdf-fp4idx.env](content/items/artifacts/001-B0bestixpggdf-fp4idx.env) (line 7) |
| `WIKI_PATH_002` | `_F=${WIKI_PATH_002}` | [001-B0bestixpggdf-fp4idx.env](content/items/artifacts/001-B0bestixpggdf-fp4idx.env) (line 8) |
| `WIKI_PATH_003` | `source ${WIKI_PATH_003}` | [002-B0bestixpggdf-fp4idx-tk.env](content/items/artifacts/002-B0bestixpggdf-fp4idx-tk.env) (line 4) |
| `WIKI_PATH_004` | `_O=${WIKI_PATH_004}` | [002-B0bestixpggdf-fp4idx-tk.env](content/items/artifacts/002-B0bestixpggdf-fp4idx-tk.env) (line 5) |
| `WIKI_PATH_005` | `_N=${WIKI_PATH_005}` | [002-B0bestixpggdf-fp4idx-tk.env](content/items/artifacts/002-B0bestixpggdf-fp4idx-tk.env) (line 6) |
| `WIKI_PATH_006` | `W=${WIKI_PATH_006}` | [005-bench_fp4_prefill_topk.sh](content/items/artifacts/005-bench_fp4_prefill_topk.sh) (line 6) |
| `WIKI_PATH_007` | `K=$(mktemp -d ${WIKI_PATH_007}) && cp -a "$W/kit/." "$K/" && chmod -R a+rX "$K"   # node-local snapshot: kit edits never hit a running item` | [006-item_v2.sh](content/items/artifacts/006-item_v2.sh) (line 23) |
| `WIKI_PATH_009` | `-d "{\"output_dir\": \"${WIKI_PATH_009}\", \"num_steps\": ${PROFILE_STEPS:-10}, \"activities\": ${PROFILE_ACTIVITIES:-[\"GPU\"]}, \"with_stack\": ${PROFILE` | [006-item_v2.sh](content/items/artifacts/006-item_v2.sh) (line 99) |
| `WIKI_PATH_010` | `MODEL=${WIKI_PATH_010}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 4) |
| `WIKI_PATH_011` | `WORK_DIR=${WIKI_PATH_011}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 7) |
| `WIKI_PATH_012` | `PREFILL_ENV_EXTRA=MC_CUSTOM_TOPO_JSON=${WIKI_PATH_012} SGLANG_USE_GLUON_DSA_PREFILL_LOGITS=1\ SGLANG_GLM_DENSE_FP8=1` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 32) |
| `WIKI_PATH_013` | `DECODE_ENV_EXTRA=MC_CUSTOM_TOPO_JSON=${WIKI_PATH_013} SGLANG_DSA_TOPK_TRITON=1\ SGLANG_USE_ROCM700A=0\ SGLANG_HIP_DP_FUSED_PAD_GATHER=1\ SGLANG_HIP_DP_MASK` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 33) |
| `WIKI_PATH_014` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_014} ${WIKI_PATH_015} ${WIKI_PATH_016}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 34) |
| `WIKI_PATH_015` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_014} ${WIKI_PATH_015} ${WIKI_PATH_016}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 34) |
| `WIKI_PATH_016` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_014} ${WIKI_PATH_015} ${WIKI_PATH_016}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 34) |
| `WIKI_PATH_017` | `PREFILL_MOUNT_EXTRA=${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_018` | `PREFILL_MOUNT_EXTRA=${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_019` | `PREFILL_MOUNT_EXTRA=${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_020` | `FILL_MOUNT_EXTRA=${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_021` | `${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_022` | `${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_023` | `${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_024` | `${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_025` | `${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_026` | `${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_027` | `${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_028` | `DECODE_MOUNT_EXTRA=${WIKI_PATH_028} ${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_029` | `DECODE_MOUNT_EXTRA=${WIKI_PATH_028} ${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_030` | `DECODE_MOUNT_EXTRA=${WIKI_PATH_028} ${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_031` | `CODE_MOUNT_EXTRA=${WIKI_PATH_028} ${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_032` | `${WIKI_PATH_028} ${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_033` | `${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_034` | `${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_035` | `${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_036` | `${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_037` | `${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${WIKI_PATH_018} ${` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_038` | `${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${WIKI_PATH_018} ${WIKI_PATH_019} ${` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_039` | `${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_040` | `${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_041` | `INFMAX_CONTAINER_WORKSPACE=${WIKI_PATH_041}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 1) |
| `WIKI_PATH_042` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_042}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 44) |
| `WIKI_PATH_043` | `AIPERF_RUNTIME_DIR=${WIKI_PATH_043}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 45) |
| `WIKI_PATH_044` | `AIPERF_DATASET_MMAP_CACHE_DIR=${WIKI_PATH_044}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 46) |
| `WIKI_PATH_045` | `MPLCONFIGDIR=${WIKI_PATH_045}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 47) |
| `WIKI_PATH_046` | `HF_HOME=${WIKI_PATH_046}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 48) |
| `WIKI_PATH_047` | `UV_PYTHON_INSTALL_DIR=${WIKI_PATH_047}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 49) |
| `WIKI_PATH_048` | `UV_CONSTRAINT=${WIKI_PATH_048}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 50) |
| `WIKI_PATH_049` | `XDG_CACHE_HOME=${WIKI_PATH_049}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 51) |
| `WIKI_PATH_050` | `XDG_CONFIG_HOME=${WIKI_PATH_050}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 52) |
| `WIKI_PATH_051` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_051}` | [015-runtime.env](content/items/artifacts/015-runtime.env) (line 44) |
| `WIKI_PATH_052` | `UV_CONSTRAINT=${WIKI_PATH_052}` | [015-runtime.env](content/items/artifacts/015-runtime.env) (line 50) |
| `WIKI_PATH_053` | `PREFILL_MOUNT_EXTRA=${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_053} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024}` | [019-engine-config.env](content/items/artifacts/019-engine-config.env) (line 35) |
| `WIKI_PATH_054` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_054}` | [020-runtime.env](content/items/artifacts/020-runtime.env) (line 44) |
| `WIKI_PATH_055` | `UV_CONSTRAINT=${WIKI_PATH_055}` | [020-runtime.env](content/items/artifacts/020-runtime.env) (line 50) |
| `WIKI_PATH_056` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_056}` | [025-runtime.env](content/items/artifacts/025-runtime.env) (line 44) |
| `WIKI_PATH_057` | `UV_CONSTRAINT=${WIKI_PATH_057}` | [025-runtime.env](content/items/artifacts/025-runtime.env) (line 50) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Full per-request AgentX and underlying steady-state traces not committed; score and effective config, launch script, gate and operator output retained. Historical projection can verify measured intervention scope, not full independent scoring replay.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-B0bestixpggdf-fp4idx.env](content/items/artifacts/001-B0bestixpggdf-fp4idx.env)
- [002-B0bestixpggdf-fp4idx-tk.env](content/items/artifacts/002-B0bestixpggdf-fp4idx-tk.env)
- [003-sglang-fp4idx-tk-on-fp4idx.diff](content/items/artifacts/003-sglang-fp4idx-tk-on-fp4idx.diff)
- [004-bench_fp4_prefill_topk.py](content/items/artifacts/004-bench_fp4_prefill_topk.py)
- [005-bench_fp4_prefill_topk.sh](content/items/artifacts/005-bench_fp4_prefill_topk.sh)
- [006-item_v2.sh](content/items/artifacts/006-item_v2.sh)
- [007-summary.txt](content/items/artifacts/007-summary.txt)
- [009-engine-config.env](content/items/artifacts/009-engine-config.env)
- [010-runtime.env](content/items/artifacts/010-runtime.env)
- [011-kfd_evictions.txt](content/items/artifacts/011-kfd_evictions.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [014-engine-config.env](content/items/artifacts/014-engine-config.env)
- [015-runtime.env](content/items/artifacts/015-runtime.env)
- [016-kfd_evictions.txt](content/items/artifacts/016-kfd_evictions.txt)
- [017-summary.txt](content/items/artifacts/017-summary.txt)
- [019-engine-config.env](content/items/artifacts/019-engine-config.env)
- [020-runtime.env](content/items/artifacts/020-runtime.env)
- [021-kfd_evictions.txt](content/items/artifacts/021-kfd_evictions.txt)
- [022-summary.txt](content/items/artifacts/022-summary.txt)
- [024-engine-config.env](content/items/artifacts/024-engine-config.env)
- [025-runtime.env](content/items/artifacts/025-runtime.env)
- [026-kfd_evictions.txt](content/items/artifacts/026-kfd_evictions.txt)
- [027-summary.txt](content/items/artifacts/027-summary.txt)
- [028-engine-config.env](content/items/artifacts/028-engine-config.env)
- [029-kfd_evictions.txt](content/items/artifacts/029-kfd_evictions.txt)
- [030-summary.txt](content/items/artifacts/030-summary.txt)
- [031-engine-config.env](content/items/artifacts/031-engine-config.env)
- [032-kfd_evictions.txt](content/items/artifacts/032-kfd_evictions.txt)
- [033-summary.txt](content/items/artifacts/033-summary.txt)
