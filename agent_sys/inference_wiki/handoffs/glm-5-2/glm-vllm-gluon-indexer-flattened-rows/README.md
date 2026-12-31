# GLM-5.2 vLLM Gluon flattened-row FP8 indexer in aggregate decode

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:vllm` `evidence:e2e-unverified` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:aggregated` `main-kernel:dsa-indexer` `main_propose:analysis` `method:kernel-forge` `model:glm-5-2` `moe:routed` `quality:operator-validated` `scope:aggregated` `stage:d` `workload:random`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kf_kernel_optimization/README.md).

## Purpose

Check flattened-row indexer execution in aggregate decode. The overlays and their function test can be rebuilt from this Handoff and a vLLM v0.34.0 image; the operator benchmark and the aggregate decode runs are a historical record that cannot be rebuilt from the Wiki alone.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm MI355X DP4 MTP3 synthetic 64k/4k decode, aggregate A/B, not DI throughput. vLLM actual flattening next_n=1, group width 4. U12/sglang#47897 port later duplicated by vLLM #68596.

Original run identities: `A1-aggK`, `A1-aggR`, `A2-r6-v3`, `A2-r7-v3`, `A3-1-operator`.

## Results

Actual vLLM flattened FP8 paged MQA operator at 104 rows 247.9→110.8 us (2.24×), 16–128 rows 2.24–2.54×; corrected v3 trace 68.0–68.3 us against native 138–146 us. A1 matched pure decode windows p50 52.93→50.89 ms (-3.9%); r6 v3 51.45 ms (-2.7%), r7 v3 51.04 ms.

Comparison: Active-path A1 explicit group width and v3 metadata-derived group width; opposite GPU halves matched; compare original baseline with corrected v3, avoid earlier inactive A/A tests.

Validation: A1 smoke 5/5, GSM8K 196 vs 197/200, long needle 32/32 and filler 31/32 vs 32/32; v3 197/200 and 32/32+31/32. Function tests maximum difference 7.6e-6 and CUDA graph swap-content replay pass (`results/a3-1/overlay-v3-test.txt`).

### Retained output and validation examples

- [001-paged_logits.txt](content/items/artifacts/001-paged_logits.txt)
- [002-overlay-test.txt](content/items/artifacts/002-overlay-test.txt)
- [004-check.txt](content/items/artifacts/004-check.txt)
- [005-bench-aggK-summary.json](content/items/artifacts/005-bench-aggK-summary.json)
- [glm-vllm-fused-shared-expert-non-ep/006-bench-aggR-summary.json](../glm-vllm-fused-shared-expert-non-ep/content/items/artifacts/006-bench-aggR-summary.json)
- [007-gate-aggK.out](content/items/artifacts/007-gate-aggK.out)
- [glm-vllm-fused-shared-expert-non-ep/005-gate-aggR.out](../glm-vllm-fused-shared-expert-non-ep/content/items/artifacts/005-gate-aggR.out)
- [009-aggK-dp0.txt](content/items/artifacts/009-aggK-dp0.txt)
- [glm-vllm-fused-shared-expert-non-ep/007-aggR-dp0.txt](../glm-vllm-fused-shared-expert-non-ep/content/items/artifacts/007-aggR-dp0.txt)
- [011-summary.txt](content/items/artifacts/011-summary.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [013-overlay-v3-test.txt](content/items/artifacts/013-overlay-v3-test.txt)

## Reproduction

Match next_n=1 and row groups of four. Compare the 16–128-row window, graph replay with changed inputs and the A1 pure-decode median. Report r6 and r7 separately.

Rebuild the overlays from the retained files. Each diff patches the vLLM v0.34.0 `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py`: [014-rocm_aiter_mla_sparse.py.diff](content/items/artifacts/014-rocm_aiter_mla_sparse.py.diff) is the v3 overlay of A2 r6, r7 and the a3-1 test, and [020-rocm_aiter_mla_sparse.py.diff](content/items/artifacts/020-rocm_aiter_mla_sparse.py.diff) is the v2 overlay that the kf-port study handed to track A and that A1 aggK ran with `VLLM_ROCM_DSA_GLUON_LPT_GROUP_ROWS=4`. Both import the kernel module [019-rocm_gluon_paged_mqa_logits.py](content/items/artifacts/019-rocm_gluon_paged_mqa_logits.py); place it at `vllm/v1/attention/ops/rocm_gluon_paged_mqa_logits.py`. The source records that v3 uses the same kernel file as v2. Restore [003-bench_paged_logits.py](content/items/artifacts/003-bench_paged_logits.py) as `bench_paged_logits.py` next to [016-test_overlay_logits.py](content/items/artifacts/016-test_overlay_logits.py) and run the test on one gfx950 GPU with both overlay files bind-mounted, as the source's `scripts/run_overlay_test.sh` did; the test detects v3 from the function signature. [002-overlay-test.txt](content/items/artifacts/002-overlay-test.txt) and [013-overlay-v3-test.txt](content/items/artifacts/013-overlay-v3-test.txt) are the recorded v2 and v3 outputs.

This is a historical record for the measurements. The operator benchmark measured the sglang PR #47897 kernel file, which the source fetched at run time as `sgl47897_gluon_paged_mqa_logits.py` and did not keep. The retained port keeps the module-level `_LPT_GROUP_ROWS` and `_LPT_NG2` and the call that the benchmark makes, but it is not the measured module, so a run with it is a substitution rather than a rebuild of [001-paged_logits.txt](content/items/artifacts/001-paged_logits.txt). The A1 and A2 engine runs used track A's deployment scripts, which are listed under Limitations.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [003-bench_paged_logits.py](content/items/artifacts/003-bench_paged_logits.py)
- [014-rocm_aiter_mla_sparse.py.diff](content/items/artifacts/014-rocm_aiter_mla_sparse.py.diff)
- [glm-vllm-agrs-full-capture/018-decode_window.py](../glm-vllm-agrs-full-capture/content/items/artifacts/018-decode_window.py)
- [016-test_overlay_logits.py](content/items/artifacts/016-test_overlay_logits.py)
- [017-a1_pair_up.sh](content/items/artifacts/017-a1_pair_up.sh)
- [018-a1_run.sh](content/items/artifacts/018-a1_run.sh)
- [019-rocm_gluon_paged_mqa_logits.py](content/items/artifacts/019-rocm_gluon_paged_mqa_logits.py)
- [020-rocm_aiter_mla_sparse.py.diff](content/items/artifacts/020-rocm_aiter_mla_sparse.py.diff)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='${WIKI_PATH_001}', speculative_config=SpeculativeConfig(method='mtp', model='${WIKI_P` | [004-check.txt](content/items/artifacts/004-check.txt) (line 6) |
| `WIKI_PATH_003` | `e n=200 errors=0 correct=196/200 (0.980) bad_start=0 gar; {"file": "${WIKI_PATH_003}", "n_req": 104, "window_s": 55.4, "window_start_s": 210.6, "excluded` | [011-summary.txt](content/items/artifacts/011-summary.txt) (line 1) |
| `WIKI_PATH_004` | `e n=200 errors=0 correct=197/200 (0.985) bad_start=0 gar; {"file": "${WIKI_PATH_004}", "n_req": 104, "window_s": 57.5, "window_start_s": 211.7, "excluded` | [011-summary.txt](content/items/artifacts/011-summary.txt) (line 2) |
| `WIKI_PATH_005` | `e n=200 errors=0 correct=197/200 (0.985) bad_start=0 gar; {"file": "${WIKI_PATH_005}", "n_req": 104, "window_s": 55.7, "window_start_s": 213.2, "excluded` | [012-summary.txt](content/items/artifacts/012-summary.txt) (line 1) |
| `WIKI_PATH_006` | `e n=200 errors=0 correct=199/200 (0.995) bad_start=0 gar; {"file": "${WIKI_PATH_006}", "n_req": 104, "window_s": 52.5, "window_start_s": 213.3, "excluded` | [012-summary.txt](content/items/artifacts/012-summary.txt) (line 2) |
| `WIKI_PATH_007` | `R=${R:-${WIKI_PATH_007}}` | [017-a1_pair_up.sh](content/items/artifacts/017-a1_pair_up.sh) (line 6) |

## Limitations

The v3 overlay differs from the initial kernel. These aggregate decode timings do not measure DI throughput. The operator benchmark and the aggregate decode runs are a historical record that cannot be rebuilt from the Wiki alone.

Raw trace files not retained; graph replay tests and summary per-step/bench/gate outputs are retained. A1 deployment launch scripts present.

The benchmark module `sgl47897_gluon_paged_mqa_logits.py` is absent from the pinned sources: the source fetched the sglang PR #47897 kernel file at head 8a9f215cb422ab507f00537c695ecccf1cfbe329 at run time and did not keep it (2c533079afd3052fae4b667cfc9515dcbc9cdd44:contributor/vllm-kf-port-20261117/scripts/upstream-src/README.txt:451d63820fe36273808b022fac561eda0044c93f306ad3fe94696981d3cbcebb, 2c533079afd3052fae4b667cfc9515dcbc9cdd44:contributor/vllm-kf-port-20261117/scripts/upstream-src/sglang-pr-heads.txt:ed54ec609c1055d48618e00c333a3ddc65ee28596625820e650e96bbf2216af1). 019-rocm_gluon_paged_mqa_logits.py is the vLLM port of that file with NG2 32 and the group size as a call parameter, so a benchmark run with it does not rebuild 001-paged_logits.txt.

Deployment scripts: the A1 launchers run track A's `scripts/agg_up.sh`, `scripts/vllm_up.sh`, `scripts/gate.sh`, `scripts/decode_bench.sh` and `scripts/trace_cat.py` from the run directory. content/items/code/track-a-scripts/ ships `agg_up.sh` (excerpt: the stock, gluon, gluon3, comm and commv modes), `decode_bench.sh` with its `trace_when_decoding.sh`, and `trace_cat.py`, which printed the breakdowns 009 and 010. They derive from the source's copies of track A's scripts, whose first committed revisions, made after A1, differ only in that `agg_up.sh` lacked `commv` and `decode_bench.sh` called `scripts/decode_window.py` (015) without `--trace` and `--bins`. `scripts/vllm_up.sh` and `scripts/gate.sh` are the P4D4 kit's copies in handoffs/glm-5-2/glm-vllm-sparse-metadata-syncskip (content/items/code/p4d4-kit/, which also lists the gate's probes); track A's `vllm_up.sh` differs only in the `vta-` prefix of its container volumes and lock file. The gate's GSM8K samples are not shipped.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-paged_logits.txt](content/items/artifacts/001-paged_logits.txt)
- [002-overlay-test.txt](content/items/artifacts/002-overlay-test.txt)
- [003-bench_paged_logits.py](content/items/artifacts/003-bench_paged_logits.py)
- [004-check.txt](content/items/artifacts/004-check.txt)
- [005-bench-aggK-summary.json](content/items/artifacts/005-bench-aggK-summary.json)
- [glm-vllm-fused-shared-expert-non-ep/006-bench-aggR-summary.json](../glm-vllm-fused-shared-expert-non-ep/content/items/artifacts/006-bench-aggR-summary.json)
- [007-gate-aggK.out](content/items/artifacts/007-gate-aggK.out)
- [glm-vllm-fused-shared-expert-non-ep/005-gate-aggR.out](../glm-vllm-fused-shared-expert-non-ep/content/items/artifacts/005-gate-aggR.out)
- [009-aggK-dp0.txt](content/items/artifacts/009-aggK-dp0.txt)
- [glm-vllm-fused-shared-expert-non-ep/007-aggR-dp0.txt](../glm-vllm-fused-shared-expert-non-ep/content/items/artifacts/007-aggR-dp0.txt)
- [011-summary.txt](content/items/artifacts/011-summary.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [013-overlay-v3-test.txt](content/items/artifacts/013-overlay-v3-test.txt)
- [014-rocm_aiter_mla_sparse.py.diff](content/items/artifacts/014-rocm_aiter_mla_sparse.py.diff)
- [glm-vllm-agrs-full-capture/018-decode_window.py](../glm-vllm-agrs-full-capture/content/items/artifacts/018-decode_window.py)
- [016-test_overlay_logits.py](content/items/artifacts/016-test_overlay_logits.py)
- [017-a1_pair_up.sh](content/items/artifacts/017-a1_pair_up.sh)
- [018-a1_run.sh](content/items/artifacts/018-a1_run.sh)
- [019-rocm_gluon_paged_mqa_logits.py](content/items/artifacts/019-rocm_gluon_paged_mqa_logits.py)
- [020-rocm_aiter_mla_sparse.py.diff](content/items/artifacts/020-rocm_aiter_mla_sparse.py.diff)
