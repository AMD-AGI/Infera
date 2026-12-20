# GLM-5.2 SGLang-main target dense online fp8

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `bottleneck:kernel` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:gemm` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 SGLang-main 22b626be16 MI355X P4D4 target dense-layer online FP8 rowwise scaling/hipBLASLt, no draft/lm_head/indexer wq_b quantization, Dec5–7. Independent operator/capacity evidence; actual score context only.

Original run identities: `B0bestixpgg-c104`, `B0bestixpggdf-c104`, `B0bestixpggdf-c104-rep`, `B0bestixpdf-gate`, `B0bestixpggdf-gate-ref`, `dfp8-bench-r2`.

## Results

Actual one-GPU graph microbench dense per-decode-step M56 6.27→4.40 ms (includes activation quantization), M68 5.50→4.87, M128 6.88→5.52; measured D KV3,129,856→3,370,048 (+7.67%). Source real gate GSM8K97.5%, AL3.63. C104 actual54,008 and54,030 repeated, but prior BF16 pgg51,951 different node and same-node repeat invalid; no attribution of +4% E2E.

Comparison: Identical offline GEMM shape and data using BF16 vs rowwise FP8 with activation quantization, actual startup KV capacity. Serving BF16 vs FP8 cross-node invalid for isolated gain, do not use.

Validation: Actual r2 bench summary measured relative error~0.0375 under quantization, initial bench rc1 excluded. D34 real gate GSM8K97.5 vs96.4, cold/hot long-prefix smoke pass, real acceptance3.63 vs3.67; later B0bestixpggdf-gate-ref also passes. Preserve stated quantization correctness scope rather than bit exact.

### Retained output and validation examples

- [005-summary.txt](content/items/artifacts/005-summary.txt)
- [007-engine-config.env](content/items/artifacts/007-engine-config.env)
- [008-runtime.env](content/items/artifacts/008-runtime.env)
- [009-kfd_evictions.txt](content/items/artifacts/009-kfd_evictions.txt)
- [010-summary.txt](content/items/artifacts/010-summary.txt)
- [012-engine-config.env](content/items/artifacts/012-engine-config.env)
- [013-runtime.env](content/items/artifacts/013-runtime.env)
- [014-kfd_evictions.txt](content/items/artifacts/014-kfd_evictions.txt)
- [015-summary.txt](content/items/artifacts/015-summary.txt)
- [017-engine-config.env](content/items/artifacts/017-engine-config.env)
- [018-runtime.env](content/items/artifacts/018-runtime.env)
- [019-kfd_evictions.txt](content/items/artifacts/019-kfd_evictions.txt)
- [020-summary.txt](content/items/artifacts/020-summary.txt)
- [021-engine-config.env](content/items/artifacts/021-engine-config.env)
- [022-kfd_evictions.txt](content/items/artifacts/022-kfd_evictions.txt)
- [023-summary.txt](content/items/artifacts/023-summary.txt)
- [024-engine-config.env](content/items/artifacts/024-engine-config.env)
- [025-kfd_evictions.txt](content/items/artifacts/025-kfd_evictions.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-sglang-glm-dense-online-fp8-on-22b626be16.diff](content/items/artifacts/001-sglang-glm-dense-online-fp8-on-22b626be16.diff)
- [002-bench_dense_fp8.py](content/items/artifacts/002-bench_dense_fp8.py)
- [003-bench_dense_fp8.sh](content/items/artifacts/003-bench_dense_fp8.sh)
- [004-B0bestixpggdf.env](content/items/artifacts/004-B0bestixpggdf.env)
- [007-engine-config.env](content/items/artifacts/007-engine-config.env)
- [008-runtime.env](content/items/artifacts/008-runtime.env)
- [012-engine-config.env](content/items/artifacts/012-engine-config.env)
- [013-runtime.env](content/items/artifacts/013-runtime.env)
- [017-engine-config.env](content/items/artifacts/017-engine-config.env)
- [018-runtime.env](content/items/artifacts/018-runtime.env)
- [021-engine-config.env](content/items/artifacts/021-engine-config.env)
- [024-engine-config.env](content/items/artifacts/024-engine-config.env)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `W=${WIKI_PATH_001}` | [003-bench_dense_fp8.sh](content/items/artifacts/003-bench_dense_fp8.sh) (line 5) |
| `WIKI_PATH_002` | `source ${WIKI_PATH_002}` | [004-B0bestixpggdf.env](content/items/artifacts/004-B0bestixpggdf.env) (line 4) |
| `WIKI_PATH_003` | `_Q=${WIKI_PATH_003}` | [004-B0bestixpggdf.env](content/items/artifacts/004-B0bestixpggdf.env) (line 5) |
| `WIKI_PATH_004` | `MODEL=${WIKI_PATH_004}` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 4) |
| `WIKI_PATH_005` | `WORK_DIR=${WIKI_PATH_005}` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 7) |
| `WIKI_PATH_006` | `PREFILL_ENV_EXTRA=MC_CUSTOM_TOPO_JSON=${WIKI_PATH_006} SGLANG_USE_GLUON_DSA_PREFILL_LOGITS=1` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 32) |
| `WIKI_PATH_007` | `DECODE_ENV_EXTRA=MC_CUSTOM_TOPO_JSON=${WIKI_PATH_007} SGLANG_DSA_TOPK_TRITON=1\ SGLANG_USE_ROCM700A=0\ SGLANG_HIP_DP_FUSED_PAD_GATHER=1\ SGLANG_HIP_DP_MASK` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 33) |
| `WIKI_PATH_008` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_008} ${WIKI_PATH_009} ${WIKI_PATH_010}` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 34) |
| `WIKI_PATH_009` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_008} ${WIKI_PATH_009} ${WIKI_PATH_010}` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 34) |
| `WIKI_PATH_010` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_008} ${WIKI_PATH_009} ${WIKI_PATH_010}` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 34) |
| `WIKI_PATH_011` | `PREFILL_MOUNT_EXTRA=\ ${WIKI_PATH_011} ${WIKI_PATH_012}` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 35) |
| `WIKI_PATH_012` | `PREFILL_MOUNT_EXTRA=\ ${WIKI_PATH_011} ${WIKI_PATH_012}` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 35) |
| `WIKI_PATH_013` | `DECODE_MOUNT_EXTRA=\ ${WIKI_PATH_013} ${WIKI_PATH_014} ${WIKI_PATH_015} ${WIKI_PATH_016} ${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 36) |
| `WIKI_PATH_014` | `DECODE_MOUNT_EXTRA=\ ${WIKI_PATH_013} ${WIKI_PATH_014} ${WIKI_PATH_015} ${WIKI_PATH_016} ${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 36) |
| `WIKI_PATH_015` | `DECODE_MOUNT_EXTRA=\ ${WIKI_PATH_013} ${WIKI_PATH_014} ${WIKI_PATH_015} ${WIKI_PATH_016} ${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 36) |
| `WIKI_PATH_016` | `DE_MOUNT_EXTRA=\ ${WIKI_PATH_013} ${WIKI_PATH_014} ${WIKI_PATH_015} ${WIKI_PATH_016} ${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 36) |
| `WIKI_PATH_017` | `${WIKI_PATH_013} ${WIKI_PATH_014} ${WIKI_PATH_015} ${WIKI_PATH_016} ${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 36) |
| `WIKI_PATH_018` | `${WIKI_PATH_014} ${WIKI_PATH_015} ${WIKI_PATH_016} ${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 36) |
| `WIKI_PATH_019` | `${WIKI_PATH_015} ${WIKI_PATH_016} ${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 36) |
| `WIKI_PATH_020` | `${WIKI_PATH_016} ${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 36) |
| `WIKI_PATH_021` | `${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025}` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 36) |
| `WIKI_PATH_022` | `${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025}` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 36) |
| `WIKI_PATH_023` | `${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025}` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 36) |
| `WIKI_PATH_024` | `${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025}` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 36) |
| `WIKI_PATH_025` | `${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025}` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 36) |
| `WIKI_PATH_026` | `INFMAX_CONTAINER_WORKSPACE=${WIKI_PATH_026}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 1) |
| `WIKI_PATH_027` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_027}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 44) |
| `WIKI_PATH_028` | `AIPERF_RUNTIME_DIR=${WIKI_PATH_028}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 45) |
| `WIKI_PATH_029` | `AIPERF_DATASET_MMAP_CACHE_DIR=${WIKI_PATH_029}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 46) |
| `WIKI_PATH_030` | `MPLCONFIGDIR=${WIKI_PATH_030}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 47) |
| `WIKI_PATH_031` | `HF_HOME=${WIKI_PATH_031}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 48) |
| `WIKI_PATH_032` | `UV_PYTHON_INSTALL_DIR=${WIKI_PATH_032}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 49) |
| `WIKI_PATH_033` | `UV_CONSTRAINT=${WIKI_PATH_033}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 50) |
| `WIKI_PATH_034` | `XDG_CACHE_HOME=${WIKI_PATH_034}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 51) |
| `WIKI_PATH_035` | `XDG_CONFIG_HOME=${WIKI_PATH_035}` | [008-runtime.env](content/items/artifacts/008-runtime.env) (line 52) |
| `WIKI_PATH_036` | `PREFILL_MOUNT_EXTRA=\ ${WIKI_PATH_011} ${WIKI_PATH_036} ${WIKI_PATH_003}` | [012-engine-config.env](content/items/artifacts/012-engine-config.env) (line 35) |
| `WIKI_PATH_037` | `${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_037} ${WIKI_PATH_003}` | [012-engine-config.env](content/items/artifacts/012-engine-config.env) (line 36) |
| `WIKI_PATH_038` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_038}` | [013-runtime.env](content/items/artifacts/013-runtime.env) (line 44) |
| `WIKI_PATH_039` | `UV_CONSTRAINT=${WIKI_PATH_039}` | [013-runtime.env](content/items/artifacts/013-runtime.env) (line 50) |
| `WIKI_PATH_040` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_040}` | [018-runtime.env](content/items/artifacts/018-runtime.env) (line 44) |
| `WIKI_PATH_041` | `UV_CONSTRAINT=${WIKI_PATH_041}` | [018-runtime.env](content/items/artifacts/018-runtime.env) (line 50) |
| `WIKI_PATH_042` | `DECODE_MOUNT_EXTRA=\ ${WIKI_PATH_042} ${WIKI_PATH_043} ${WIKI_PATH_044} ${WIKI_PATH_045} ${WIKI_PATH_036} ${WIKI_PATH_003}` | [021-engine-config.env](content/items/artifacts/021-engine-config.env) (line 36) |
| `WIKI_PATH_043` | `DECODE_MOUNT_EXTRA=\ ${WIKI_PATH_042} ${WIKI_PATH_043} ${WIKI_PATH_044} ${WIKI_PATH_045} ${WIKI_PATH_036} ${WIKI_PATH_003}` | [021-engine-config.env](content/items/artifacts/021-engine-config.env) (line 36) |
| `WIKI_PATH_044` | `DECODE_MOUNT_EXTRA=\ ${WIKI_PATH_042} ${WIKI_PATH_043} ${WIKI_PATH_044} ${WIKI_PATH_045} ${WIKI_PATH_036} ${WIKI_PATH_003}` | [021-engine-config.env](content/items/artifacts/021-engine-config.env) (line 36) |
| `WIKI_PATH_045` | `DE_MOUNT_EXTRA=\ ${WIKI_PATH_042} ${WIKI_PATH_043} ${WIKI_PATH_044} ${WIKI_PATH_045} ${WIKI_PATH_036} ${WIKI_PATH_003}` | [021-engine-config.env](content/items/artifacts/021-engine-config.env) (line 36) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Scored same-node BF16 comparator unavailable (repeat invalid); operator and actual capacity/quality measurements present. No e2e gain assertion.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-sglang-glm-dense-online-fp8-on-22b626be16.diff](content/items/artifacts/001-sglang-glm-dense-online-fp8-on-22b626be16.diff)
- [002-bench_dense_fp8.py](content/items/artifacts/002-bench_dense_fp8.py)
- [003-bench_dense_fp8.sh](content/items/artifacts/003-bench_dense_fp8.sh)
- [004-B0bestixpggdf.env](content/items/artifacts/004-B0bestixpggdf.env)
- [005-summary.txt](content/items/artifacts/005-summary.txt)
- [007-engine-config.env](content/items/artifacts/007-engine-config.env)
- [008-runtime.env](content/items/artifacts/008-runtime.env)
- [009-kfd_evictions.txt](content/items/artifacts/009-kfd_evictions.txt)
- [010-summary.txt](content/items/artifacts/010-summary.txt)
- [012-engine-config.env](content/items/artifacts/012-engine-config.env)
- [013-runtime.env](content/items/artifacts/013-runtime.env)
- [014-kfd_evictions.txt](content/items/artifacts/014-kfd_evictions.txt)
- [015-summary.txt](content/items/artifacts/015-summary.txt)
- [017-engine-config.env](content/items/artifacts/017-engine-config.env)
- [018-runtime.env](content/items/artifacts/018-runtime.env)
- [019-kfd_evictions.txt](content/items/artifacts/019-kfd_evictions.txt)
- [020-summary.txt](content/items/artifacts/020-summary.txt)
- [021-engine-config.env](content/items/artifacts/021-engine-config.env)
- [022-kfd_evictions.txt](content/items/artifacts/022-kfd_evictions.txt)
- [023-summary.txt](content/items/artifacts/023-summary.txt)
- [024-engine-config.env](content/items/artifacts/024-engine-config.env)
- [025-kfd_evictions.txt](content/items/artifacts/025-kfd_evictions.txt)
- [026-summary.txt](content/items/artifacts/026-summary.txt)
