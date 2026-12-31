# GLM-5.2 vLLM sorted exact Triton decode top-k

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:dsa-indexer` `main-kernel:top-k` `main_propose:analysis` `method:kernel-forge` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kf_kernel_optimization/README.md).

## Purpose

Historical record of the a18 sorted exact top-k comparison over long production rows. The measured top-k overlay can be rebuilt from retained Wiki files and a vLLM v0.34.0 image; the serving pair cannot be rebuilt from the Wiki alone.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm MI355X P4D4 C104, target/draft tested exact top-k; Nov 24. Actual long-tail rows can extend to 500–800k. The AgentX timing used simulated acceptance 2.99. The base m10/a-series stack ran a 1.9 TB (1.73 TiB) prefill CPU KV tier, above the later-identified InferenceX per-role cap of about 1.47 TiB for the 4-GPU prefill; absolute scores and prefill-side deltas are not validated under that cap.

Original run identities: `a18-A`, `a18-B`, `a21-gate`, `a25-S-shadow`, `topk-prod3`.

## Results

Sorted-output v3 Triton exact top-k a18 matched same-node 53,730→54,484 tok/s/GPU (+1.40%); production-shape long-tail ~70 us/call. Earlier v1 slow whole-row path and v2 unordered indices worsened downstream sparse MLA; valid v3 sorts indices. The a18 pair is one run per arm, which the author later placed within single-run noise. A later AgentX C152 2×2 of the nightly port (switch only, same node, simulated acceptance 3.33) measured 68,925 / 67,731 tok/s/GPU off and 69,507 / 70,108 on, +2.2% on average.

Comparison: a18 matched same node vLLM native top-k vs v3 sorted top-k. a25/S shadow compare uses production actual logits and separate gate; same selected values up to ties. Synthetic and later-nightly throughput are separate scopes; the later switch-only nightly-port A/B on synthetic loads is recorded under the limitations. The author's later noise note cites 3.5% between two same-config AgentX runs of the later C152 setup; three a8-configuration runs at C104 on v0.34 spread 0.5%.

Validation: a18 initially AL 3.407 appeared lower; a21 repeated gates and fit showed runaway max-length answers distort AL; all-layer Triton 3.356 vs stock 3.352 excluding runaway tokens. Identical same-node target-only a21 gates A1/A2 measured real acceptance 3.392 vs 3.519 (3.7% variation) with 1 vs 4 max-length runaway responses; the 13-gate fit puts runaway responses at 3.970. a25/S production shadow exact values, only tie-set differences; gate real AL 3.481. Source actual shadow and probe logs retained.

### Retained output and validation examples

- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-window_tput.txt](content/items/artifacts/005-window_tput.txt)
- [006-kernel-dist-dp1.txt](content/items/artifacts/006-kernel-dist-dp1.txt)
- [007-score-a18-A.env](content/items/artifacts/007-score-a18-A.env)
- [008-config.txt](content/items/artifacts/008-config.txt)
- [009-score.txt](content/items/artifacts/009-score.txt)
- [010-summary.txt](content/items/artifacts/010-summary.txt)
- [011-health.txt](content/items/artifacts/011-health.txt)
- [012-gate.txt](content/items/artifacts/012-gate.txt)
- [013-probe-stats.out](content/items/artifacts/013-probe-stats.out)
- [glm-vllm-nonexpert-dense-fp8/014-longctx.out](../glm-vllm-nonexpert-dense-fp8/content/items/artifacts/014-longctx.out)
- [015-window_tput.txt](content/items/artifacts/015-window_tput.txt)
- [016-kernel-dist-dp1.txt](content/items/artifacts/016-kernel-dist-dp1.txt)
- [017-score-a18-B.env](content/items/artifacts/017-score-a18-B.env)
- [018-config.txt](content/items/artifacts/018-config.txt)
- [060-overlay-build-test.txt](content/items/artifacts/060-overlay-build-test.txt)

### Acceptance variation across identical gates

This analysis identifies the source of acceptance variation between otherwise identical model gates (independent gate runs, Nov 24; original run identities `a21-A1`, `a21-A2`, `a25-S`, `gate-accept-fit`). Identical same-node target-only top-k gates a21 A1/A2 measured real acceptance 3.392 vs 3.519 (3.7% variation), caused by random max-length runaway responses (1 vs 4): temperature 0 did not make request lengths deterministic across different batch compositions. Across 13 gate repeats the fitted non-runaway acceptance was 3.352 for stock and 3.356 for all-layer Triton, and runaway responses fitted 3.970. The production shadow test then confirmed exact selected values apart from ties. This corrected the initial, erroneous attribution of the acceptance difference to top-k precision.

The comparison repeats the same configuration and groups the gates by candidate and response cap. The gate metric is kept unadjusted: the fit only analyzes the cause, and qualification uses the independent gate result and policy. [064-README.md](content/items/artifacts/064-README.md) is the source report's analysis (lines 454-503, translated) with the a21 table, the 13-gate fit and the a25-S shadow totals. [024-gate_accept_fit.py](content/items/artifacts/024-gate_accept_fit.py) derives the per-group acceptance, [025-gate_mix.py](content/items/artifacts/025-gate_mix.py) lists the generation length of each request in each gate, and [031-fit-1124-1915.txt](content/items/artifacts/031-fit-1124-1915.txt) is the fit output of the later 15-gate refit with the per-gate a21 A1 and A2 values. The a25-S gate retained [022-shadow-lines.txt](content/items/artifacts/022-shadow-lines.txt), which verifies selected-value parity and the tie differences, [glm-vllm-decode-kv-budget-097/002-gate.txt](../glm-vllm-decode-kv-budget-097/content/items/artifacts/002-gate.txt) and [020-probe-stats.out](content/items/artifacts/020-probe-stats.out); [026-test_topk_shadow.py](content/items/artifacts/026-test_topk_shadow.py) is the shadow comparison's unit test.

To repeat the analysis, compare the a21-A1 and A2 response lengths and cap hits, refit the 13 gates with capped responses identified separately, then inspect the a25-S production shadow values. The fitted groups explain the observed gate distribution only. Complete per-request response lengths may be in other gate artifacts and are not retained here; the fit output and tests are.

## Reproduction

This is a historical record. The a18 serving pair cannot be rebuilt exactly from the Wiki alone: both arms ran through the run directory's deployment kit and shared inputs, which the Limitations list with their functional copies (the [P4D4 deployment kit](../glm-vllm-sparse-metadata-syncskip/content/items/code/p4d4-kit/README.md) of the sync-skip Handoff), and the deployment also mounted an Infera source tree and a router binary that are not retained. Compare the retained same-node a18 results and check the a25-S production shadow separately.

Rebuild the measured decode top-k overlay from retained files. Restore [056-vpd_triton_topk_decode.py](content/items/artifacts/056-vpd_triton_topk_decode.py), [057-make_tritontopk_overlay.py](content/items/artifacts/057-make_tritontopk_overlay.py) and [058-test_tritontopk.py](content/items/artifacts/058-test_tritontopk.py) under their original names in one directory. Start from the vLLM v0.34.0 `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py` (md5 `86ebc597af6fa7a8bf8b3ce505662c63`, recorded in [060-overlay-build-test.txt](content/items/artifacts/060-overlay-build-test.txt)) and apply the U12 Gluon logits v3 diff of the [Gluon logits Handoff](../glm-vllm-gluon-indexer-flattened-rows/README.md): a18 used that overlay as the input of `make_tritontopk_overlay.py ORIG OUT`. Run `PYTHONPATH=<dir> VPD_TRITON_TOPK=1 test_tritontopk.py OUT` on one GPU; a18 recorded `triton topk overlay test passed`. [059-p4d4-pair2.sh](content/items/artifacts/059-p4d4-pair2.sh) shows how the arms used the overlay: side B set `VPD_TOPK_IMPL=triton` and side A `VPD_TOPK_IMPL=native` through the same overlay, as the score files 028 and 029 configure. The launcher's other overlay generators and analysis scripts are in the [sync-skip](../glm-vllm-sparse-metadata-syncskip/README.md), [KV-weighted DP balance](../glm-vllm-decode-kv-weighted-engine-lb/README.md), [MXFP4 dispatch](../glm-vllm-mxfp4-dispatch-historical-a7/README.md) and [DP-rank selection](../glm-vllm-engine-dp-rank-selection/README.md) Handoffs.

Inspect the v3 output order and selected-value checks against stock, including ties, with [026-test_topk_shadow.py](content/items/artifacts/026-test_topk_shadow.py). [027-bench_topk_prod.py](content/items/artifacts/027-bench_topk_prod.py) compares AITER, vLLM's in-tree kernel, the earlier A-line port [063-vllm_triton_topk_decode.py](content/items/artifacts/063-vllm_triton_topk_decode.py) and the v3 module.

For later vLLM nightlies the C152 kit carries a port: [contributor-001-17-triton-decode-topk.diff](../vllm-p4d4-c152-reproduction/content/items/code/patches/vllm/contributor-001-17-triton-decode-topk.diff) on nightly de7cf7f8, behind `VLLM_ROCM_USE_TRITON_INDEXER_DECODE_TOPK` (default off). It keeps the candidate parameters, but its guard uses the rank-local row count, so it predates the source's step-rows fix for ShardQ row sharding.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-config.txt](content/items/artifacts/001-config.txt)
- [007-score-a18-A.env](content/items/artifacts/007-score-a18-A.env)
- [008-config.txt](content/items/artifacts/008-config.txt)
- [017-score-a18-B.env](content/items/artifacts/017-score-a18-B.env)
- [018-config.txt](content/items/artifacts/018-config.txt)
- [023-score-a25-S.env](content/items/artifacts/023-score-a25-S.env)
- [024-gate_accept_fit.py](content/items/artifacts/024-gate_accept_fit.py)
- [025-gate_mix.py](content/items/artifacts/025-gate_mix.py)
- [026-test_topk_shadow.py](content/items/artifacts/026-test_topk_shadow.py)
- [027-bench_topk_prod.py](content/items/artifacts/027-bench_topk_prod.py)
- [034-engine-config.env](content/items/artifacts/034-engine-config.env)
- [046-engine-config.env](content/items/artifacts/046-engine-config.env)
- [056-vpd_triton_topk_decode.py](content/items/artifacts/056-vpd_triton_topk_decode.py)
- [057-make_tritontopk_overlay.py](content/items/artifacts/057-make_tritontopk_overlay.py)
- [058-test_tritontopk.py](content/items/artifacts/058-test_tritontopk.py)
- [059-p4d4-pair2.sh](content/items/artifacts/059-p4d4-pair2.sh)
- [061-kernel_dist.py](content/items/artifacts/061-kernel_dist.py)
- [glm-vllm-activation-cap-2048/050-gate_ok.py](../glm-vllm-activation-cap-2048/content/items/artifacts/050-gate_ok.py)
- [063-vllm_triton_topk_decode.py](content/items/artifacts/063-vllm_triton_topk_decode.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `R = os.environ["WIKI_PATH_001"]` | [024-gate_accept_fit.py](content/items/artifacts/024-gate_accept_fit.py) (line 15) |
| `WIKI_PATH_002` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_002} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [034-engine-config.env](content/items/artifacts/034-engine-config.env) (line 8) |
| `WIKI_PATH_003` | `2048-dplbkv14-gemm-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_003} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [034-engine-config.env](content/items/artifacts/034-engine-config.env) (line 1); engine image and INFERA_SRC: [rebuild notes](../glm-vllm-gem-vmm-device-copy/content/items/code/README.md) |
| `WIKI_PATH_004` | `B=${WIKI_PATH_004}` | [059-p4d4-pair2.sh](content/items/artifacts/059-p4d4-pair2.sh) (line 18) |
| `WIKI_PATH_005` | `KF=${WIKI_PATH_005}` | [059-p4d4-pair2.sh](content/items/artifacts/059-p4d4-pair2.sh) (line 19) |

## Limitations

An unordered set can select equivalent values yet slow the downstream sparse attention path. Retain the sort in timing. A later switch-only A/B of the nightly port on one image was slower on synthetic loads: decode step p50 +0.9% to +2.8% on equal-length 64K and 3K–125K inputs, and 1k/1k ITL +3.8% at c16. Each call has a fixed cost of about 52 us, and the Triton path won only for one 400K row among 8K rows at 64 or more rows. The source keeps the switch default-off and enables it in the AgentX recipe. The serving runs are a historical record that cannot be rebuilt from the Wiki alone.

Full per-request logits and trace raw not retained; actual shadow aggregates, gate and scored configs/results are committed.

Deployment kit: 059-p4d4-pair2.sh runs the run directory's `p4d4_run.sh`, `scripts/snap.sh`, `scripts/gate_p4d4.sh`, `scripts/memguard.sh` and `scripts/finish_round.sh`. handoffs/glm-5-2/glm-vllm-sparse-metadata-syncskip ships the functional part of that kit in content/items/code/p4d4-kit/, derived from the source's mirror of the directory's scripts, which is not tied to these runs; its README says what is not shipped. `scripts/trace_cat.py` is published in handoffs/glm-5-2/glm-vllm-gluon-indexer-flattened-rows (content/items/code/track-a-scripts/trace_cat.py); its a18 output is not retained.

Not repeated here, published in other Handoffs: `scripts/make_syncskip_overlay.py`, `scripts/test_syncskip.py`, `scripts/trace_gaps.py` and `scripts/steplog_summary.py` in handoffs/glm-5-2/glm-vllm-sparse-metadata-syncskip; `scripts/make_dplb_kv_overlay.py` and `scripts/test_dplb_kv.py` in handoffs/glm-5-2/glm-vllm-decode-kv-weighted-engine-lb; `scripts/make_fp4dispatch_overlay.py` and `scripts/test_fp4dispatch.py` in handoffs/glm-5-2/glm-vllm-mxfp4-dispatch-historical-a7; `scripts/dp_imbalance.py` in handoffs/glm-5-2/glm-vllm-engine-dp-rank-selection. The a18 outputs of `scripts/steplog_summary.py` are not retained.

Inputs shared by both arms: the run directory's `overlay-v3comm` copies of `ops/rocm_aiter_mla_sparse.py` (the input of `make_tritontopk_overlay.py`), `ops/rocm_gluon_paged_mqa_logits.py` and `cuda_communicator.py` correspond to vLLM v0.34.0 with 014-rocm_aiter_mla_sparse.py.diff and the kernel module 019-rocm_gluon_paged_mqa_logits.py, both in handoffs/glm-5-2/glm-vllm-gluon-indexer-flattened-rows, and to vLLM v0.34.0 with 016-cuda_communicator.py.diff in handoffs/glm-5-2/glm-vllm-agrs-full-capture. The prefill CPU-tier overlay is vLLM v0.34.0 with cpu-tier-exact-pin-gpu_worker.py.diff in handoffs/glm-5-2/glm-vllm-sparse-metadata-syncskip. The decode BF16 GEMM table came from the run directory's a4 tuning when present and otherwise from the source's table, which is 006-glm52_decode_bf16_tuned_gemm.csv in handoffs/glm-5-2/glm-vllm-decode-kv-weighted-engine-lb. `INFERA_VLLM_DP_ENGINE_LB=1` is the switch of the unmerged Infera #250, which is not part of Infera main; handoffs/glm-5-2/glm-vllm-engine-dp-rank-selection ships its `infera/engine/vllm/args.py` change as a diff for Infera main.

The topk-prod3 benchmark outputs (2c533079afd3052fae4b667cfc9515dcbc9cdd44:contributor/vllm-pd-opt-20261123/results/topk-prod3/) are not retained. That run's `triton_v` candidate was an earlier revision of vpd_triton_topk_decode.py and failed to compile, so the shipped final module does not rebuild it.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-window_tput.txt](content/items/artifacts/005-window_tput.txt)
- [006-kernel-dist-dp1.txt](content/items/artifacts/006-kernel-dist-dp1.txt)
- [007-score-a18-A.env](content/items/artifacts/007-score-a18-A.env)
- [008-config.txt](content/items/artifacts/008-config.txt)
- [009-score.txt](content/items/artifacts/009-score.txt)
- [010-summary.txt](content/items/artifacts/010-summary.txt)
- [011-health.txt](content/items/artifacts/011-health.txt)
- [012-gate.txt](content/items/artifacts/012-gate.txt)
- [013-probe-stats.out](content/items/artifacts/013-probe-stats.out)
- [glm-vllm-nonexpert-dense-fp8/014-longctx.out](../glm-vllm-nonexpert-dense-fp8/content/items/artifacts/014-longctx.out)
- [015-window_tput.txt](content/items/artifacts/015-window_tput.txt)
- [016-kernel-dist-dp1.txt](content/items/artifacts/016-kernel-dist-dp1.txt)
- [017-score-a18-B.env](content/items/artifacts/017-score-a18-B.env)
- [018-config.txt](content/items/artifacts/018-config.txt)
- [glm-vllm-decode-kv-budget-097/002-gate.txt](../glm-vllm-decode-kv-budget-097/content/items/artifacts/002-gate.txt)
- [020-probe-stats.out](content/items/artifacts/020-probe-stats.out)
- [021-longctx.out](content/items/artifacts/021-longctx.out)
- [022-shadow-lines.txt](content/items/artifacts/022-shadow-lines.txt)
- [023-score-a25-S.env](content/items/artifacts/023-score-a25-S.env)
- [024-gate_accept_fit.py](content/items/artifacts/024-gate_accept_fit.py)
- [025-gate_mix.py](content/items/artifacts/025-gate_mix.py)
- [026-test_topk_shadow.py](content/items/artifacts/026-test_topk_shadow.py)
- [027-bench_topk_prod.py](content/items/artifacts/027-bench_topk_prod.py)
- [031-fit-1124-1915.txt](content/items/artifacts/031-fit-1124-1915.txt)
- [032-agentx_conc104.json](content/items/artifacts/032-agentx_conc104.json)
- [034-engine-config.env](content/items/artifacts/034-engine-config.env)
- [036-hit_timeline.txt](content/items/artifacts/036-hit_timeline.txt)
- [042-decode_pressure.txt](content/items/artifacts/042-decode_pressure.txt)
- [043-dp_balance.txt](content/items/artifacts/043-dp_balance.txt)
- [044-agentx_conc104.json](content/items/artifacts/044-agentx_conc104.json)
- [046-engine-config.env](content/items/artifacts/046-engine-config.env)
- [048-hit_timeline.txt](content/items/artifacts/048-hit_timeline.txt)
- [054-decode_pressure.txt](content/items/artifacts/054-decode_pressure.txt)
- [055-dp_balance.txt](content/items/artifacts/055-dp_balance.txt)
- [056-vpd_triton_topk_decode.py](content/items/artifacts/056-vpd_triton_topk_decode.py)
- [057-make_tritontopk_overlay.py](content/items/artifacts/057-make_tritontopk_overlay.py)
- [058-test_tritontopk.py](content/items/artifacts/058-test_tritontopk.py)
- [059-p4d4-pair2.sh](content/items/artifacts/059-p4d4-pair2.sh)
- [060-overlay-build-test.txt](content/items/artifacts/060-overlay-build-test.txt)
- [061-kernel_dist.py](content/items/artifacts/061-kernel_dist.py)
- [glm-vllm-activation-cap-2048/050-gate_ok.py](../glm-vllm-activation-cap-2048/content/items/artifacts/050-gate_ok.py)
- [063-vllm_triton_topk_decode.py](content/items/artifacts/063-vllm_triton_topk_decode.py)
- [064-README.md](content/items/artifacts/064-README.md)
