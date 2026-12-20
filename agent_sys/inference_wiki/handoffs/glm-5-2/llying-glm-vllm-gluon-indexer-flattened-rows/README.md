# GLM-5.2 vLLM gluon indexer flattened rows

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:dsa-indexer` `main_propose:analysis` `method:kernel-forge` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kf_kernel_optimization/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm MI355X DP4 MTP3 synthetic 64k/4k decode, aggregate A/B, not DI throughput. vLLM actual flattening next_n=1, group width4. U12/sglang#47897 port later duplicated by vLLM #68596.

Original run identities: `A1-aggK`, `A1-aggR`, `A2-r6-v3`, `A2-r7-v3`, `A3-1-operator`.

## Results

Actual vLLM flattened FP8 paged MQA operator at 104 rows 247.9→110.8 us (2.24×), 16–128 rows 2.24–2.54×; corrected v3 trace 68.0–68.3 us against native 138–146 us. A1 matched pure decode windows p50 52.93→50.89 ms (-3.9%); r6 v3 51.45 ms (-2.7%), r7 v3 51.04 ms.

Comparison: Active-path A1 explicit group width and v3 metadata-derived group width; opposite GPU halves matched; compare original baseline with corrected v3, avoid earlier inactive A/A tests.

Validation: A1 smoke5/5, GSM8K196 vs197/200, long needle32/32 and filler31/32 vs32/32; v3 197/200 and 32/32+31/32. Function tests maximum difference7.6e-6 and CUDA graph swap-content replay pass (`results/a3-1/overlay-v3-test.txt`).

### Retained output and validation examples

- [001-paged_logits.txt](content/items/artifacts/001-paged_logits.txt)
- [002-overlay-test.txt](content/items/artifacts/002-overlay-test.txt)
- [004-check.txt](content/items/artifacts/004-check.txt)
- [005-bench-aggK-summary.json](content/items/artifacts/005-bench-aggK-summary.json)
- [006-bench-aggR-summary.json](content/items/artifacts/006-bench-aggR-summary.json)
- [007-gate-aggK.out](content/items/artifacts/007-gate-aggK.out)
- [008-gate-aggR.out](content/items/artifacts/008-gate-aggR.out)
- [009-aggK-dp0.txt](content/items/artifacts/009-aggK-dp0.txt)
- [010-aggR-dp0.txt](content/items/artifacts/010-aggR-dp0.txt)
- [011-summary.txt](content/items/artifacts/011-summary.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [013-overlay-v3-test.txt](content/items/artifacts/013-overlay-v3-test.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [003-bench_paged_logits.py](content/items/artifacts/003-bench_paged_logits.py)
- [014-rocm_aiter_mla_sparse.py.diff](content/items/artifacts/014-rocm_aiter_mla_sparse.py.diff)
- [015-decode_window.py](content/items/artifacts/015-decode_window.py)
- [016-test_overlay_logits.py](content/items/artifacts/016-test_overlay_logits.py)
- [017-a1_pair_up.sh](content/items/artifacts/017-a1_pair_up.sh)
- [018-a1_run.sh](content/items/artifacts/018-a1_run.sh)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='${WIKI_PATH_001}', speculative_config=SpeculativeConfig(method='mtp', model='${WIKI_PAT` | [004-check.txt](content/items/artifacts/004-check.txt) (line 6) |
| `WIKI_PATH_002` | `=False, scaleAB=False, bpreshuffle=False, not found tuned config in ${WIKI_PATH_002}, will use default config! using to` | [004-check.txt](content/items/artifacts/004-check.txt) (line 9) |
| `WIKI_PATH_003` | `e n=200 errors=0 correct=196/200 (0.980) bad_start=0 gar; {"file": "${WIKI_PATH_003}", "n_req": 104, "window_s": 55.4, "window_start_s": 210.6, "excluded_s` | [011-summary.txt](content/items/artifacts/011-summary.txt) (line 1) |
| `WIKI_PATH_004` | `e n=200 errors=0 correct=197/200 (0.985) bad_start=0 gar; {"file": "${WIKI_PATH_004}", "n_req": 104, "window_s": 57.5, "window_start_s": 211.7, "excluded_s` | [011-summary.txt](content/items/artifacts/011-summary.txt) (line 2) |
| `WIKI_PATH_005` | `e n=200 errors=0 correct=197/200 (0.985) bad_start=0 gar; {"file": "${WIKI_PATH_005}", "n_req": 104, "window_s": 55.7, "window_start_s": 213.2, "excluded_s` | [012-summary.txt](content/items/artifacts/012-summary.txt) (line 1) |
| `WIKI_PATH_006` | `e n=200 errors=0 correct=199/200 (0.995) bad_start=0 gar; {"file": "${WIKI_PATH_006}", "n_req": 104, "window_s": 52.5, "window_start_s": 213.3, "excluded_s` | [012-summary.txt](content/items/artifacts/012-summary.txt) (line 2) |
| `WIKI_PATH_007` | `R=${R:-${WIKI_PATH_007}}` | [017-a1_pair_up.sh](content/items/artifacts/017-a1_pair_up.sh) (line 6) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Raw trace files not retained; graph replay tests and summary per-step/bench/gate outputs are retained. A1 deployment launch scripts present.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-paged_logits.txt](content/items/artifacts/001-paged_logits.txt)
- [002-overlay-test.txt](content/items/artifacts/002-overlay-test.txt)
- [003-bench_paged_logits.py](content/items/artifacts/003-bench_paged_logits.py)
- [004-check.txt](content/items/artifacts/004-check.txt)
- [005-bench-aggK-summary.json](content/items/artifacts/005-bench-aggK-summary.json)
- [006-bench-aggR-summary.json](content/items/artifacts/006-bench-aggR-summary.json)
- [007-gate-aggK.out](content/items/artifacts/007-gate-aggK.out)
- [008-gate-aggR.out](content/items/artifacts/008-gate-aggR.out)
- [009-aggK-dp0.txt](content/items/artifacts/009-aggK-dp0.txt)
- [010-aggR-dp0.txt](content/items/artifacts/010-aggR-dp0.txt)
- [011-summary.txt](content/items/artifacts/011-summary.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [013-overlay-v3-test.txt](content/items/artifacts/013-overlay-v3-test.txt)
- [014-rocm_aiter_mla_sparse.py.diff](content/items/artifacts/014-rocm_aiter_mla_sparse.py.diff)
- [015-decode_window.py](content/items/artifacts/015-decode_window.py)
- [016-test_overlay_logits.py](content/items/artifacts/016-test_overlay_logits.py)
- [017-a1_pair_up.sh](content/items/artifacts/017-a1_pair_up.sh)
- [018-a1_run.sh](content/items/artifacts/018-a1_run.sh)
