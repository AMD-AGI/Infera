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

Validation: a18 initially AL 3.407 appeared lower; a21 repeated gates and fit showed runaway max-length answers distort AL; all-layer Triton 3.356 vs stock 3.352 excluding runaway tokens. a25/S production shadow exact values, only tie-set differences; gate real AL 3.481. Source actual shadow and probe logs retained.

### Retained output and validation examples

- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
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
- [014-longctx.out](content/items/artifacts/014-longctx.out)
- [015-window_tput.txt](content/items/artifacts/015-window_tput.txt)
- [016-kernel-dist-dp1.txt](content/items/artifacts/016-kernel-dist-dp1.txt)
- [017-score-a18-B.env](content/items/artifacts/017-score-a18-B.env)
- [018-config.txt](content/items/artifacts/018-config.txt)
- [060-overlay-build-test.txt](content/items/artifacts/060-overlay-build-test.txt)

## Reproduction

This is a historical record. The a18 serving pair cannot be rebuilt from the Wiki alone: both arms ran through the run directory's deployment kit and shared inputs listed under Limitations. Compare the retained same-node a18 results and check the a25-S production shadow separately.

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
- [028-score-a18-A.env](content/items/artifacts/028-score-a18-A.env)
- [029-score-a18-B.env](content/items/artifacts/029-score-a18-B.env)
- [030-score-a25-S.env](content/items/artifacts/030-score-a25-S.env)
- [034-engine-config.env](content/items/artifacts/034-engine-config.env)
- [046-engine-config.env](content/items/artifacts/046-engine-config.env)
- [056-vpd_triton_topk_decode.py](content/items/artifacts/056-vpd_triton_topk_decode.py)
- [057-make_tritontopk_overlay.py](content/items/artifacts/057-make_tritontopk_overlay.py)
- [058-test_tritontopk.py](content/items/artifacts/058-test_tritontopk.py)
- [059-p4d4-pair2.sh](content/items/artifacts/059-p4d4-pair2.sh)
- [061-kernel_dist.py](content/items/artifacts/061-kernel_dist.py)
- [062-gate_ok.py](content/items/artifacts/062-gate_ok.py)
- [063-vllm_triton_topk_decode.py](content/items/artifacts/063-vllm_triton_topk_decode.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `R = os.environ["WIKI_PATH_001"]` | [024-gate_accept_fit.py](content/items/artifacts/024-gate_accept_fit.py) (line 15) |
| `WIKI_PATH_002` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_002} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [034-engine-config.env](content/items/artifacts/034-engine-config.env) (line 8) |
| `WIKI_PATH_003` | `2048-dplbkv14-gemm-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_003} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [034-engine-config.env](content/items/artifacts/034-engine-config.env) (line 1) |
| `WIKI_PATH_004` | `B=${WIKI_PATH_004}` | [059-p4d4-pair2.sh](content/items/artifacts/059-p4d4-pair2.sh) (line 18) |
| `WIKI_PATH_005` | `KF=${WIKI_PATH_005}` | [059-p4d4-pair2.sh](content/items/artifacts/059-p4d4-pair2.sh) (line 19) |

## Limitations

An unordered set can select equivalent values yet slow the downstream sparse attention path. Retain the sort in timing. A later switch-only A/B of the nightly port on one image was slower on synthetic loads: decode step p50 +0.9% to +2.8% on equal-length 64K and 3K–125K inputs, and 1k/1k ITL +3.8% at c16. Each call has a fixed cost of about 52 us, and the Triton path won only for one 400K row among 8K rows at 64 or more rows. The source keeps the switch default-off and enables it in the AgentX recipe. The serving runs are a historical record that cannot be rebuilt from the Wiki alone.

Full per-request logits and trace raw not retained; actual shadow aggregates, gate and scored configs/results are committed.

Deployment kit not shipped: 059-p4d4-pair2.sh runs the run directory's `p4d4_run.sh`, `scripts/snap.sh`, `scripts/gate_p4d4.sh`, `scripts/memguard.sh` and `scripts/finish_round.sh`. The source keeps copies of that directory's scripts, not tied to these runs, under 2c533079afd3052fae4b667cfc9515dcbc9cdd44:contributor/vllm-pd-tools-20261117/scripts/ and contributor/vllm-pd-opt-20261123/deploy/; `scripts/trace_cat.py` is 2c533079afd3052fae4b667cfc9515dcbc9cdd44:contributor/vllm-pd-tools-20261117/scripts/trace_cat.py:4d09fe42da3841e12c092b2d5f3d9d85cfb5cb582b4b732e7050a6697847ab9d.

Not repeated here, published in other Handoffs: `scripts/make_syncskip_overlay.py`, `scripts/test_syncskip.py` and `scripts/trace_gaps.py` in handoffs/glm-5-2/glm-vllm-sparse-metadata-syncskip; `scripts/make_dplb_kv_overlay.py` and `scripts/test_dplb_kv.py` in handoffs/glm-5-2/glm-vllm-decode-kv-weighted-engine-lb; `scripts/make_fp4dispatch_overlay.py` and `scripts/test_fp4dispatch.py` in handoffs/glm-5-2/glm-vllm-mxfp4-dispatch-historical-a7; `scripts/dp_imbalance.py` in handoffs/glm-5-2/glm-vllm-engine-dp-rank-selection. `scripts/steplog_summary.py` (2c533079afd3052fae4b667cfc9515dcbc9cdd44:contributor/vllm-pd-opt-20261123/scripts/steplog_summary.py:a5718f985ee1afea6fb95034651c73234e017972f5a8670eeab384ddf6e2c374) is not shipped; its a18 outputs are not retained.

Inputs shared by both arms not shipped: the run directory's `overlay-v3comm` copies of `ops/rocm_aiter_mla_sparse.py` (the input of `make_tritontopk_overlay.py`), `ops/rocm_gluon_paged_mqa_logits.py` and `cuda_communicator.py`; the source keeps the corresponding files at 2c533079afd3052fae4b667cfc9515dcbc9cdd44:contributor/vllm-decode-trackA-20261118/overlay-v3/rocm_aiter_mla_sparse.py:b4c3a99a2e14da0e2d8565f2d1b9790a7b47f77c063ef80a226c4850a7d83bbe, 2c533079afd3052fae4b667cfc9515dcbc9cdd44:contributor/vllm-kf-port-20261117/overlay/vllm/v1/attention/ops/rocm_gluon_paged_mqa_logits.py:f229955defe719869aba06e7fed2f95ec09da0985c1ce9b1846cd18c9d91b59f and 2c533079afd3052fae4b667cfc9515dcbc9cdd44:contributor/vllm-decode-trackA-20261118/overlay-comm/cuda_communicator.py:6b3c844eba2ea8d9df3029c5554ad60902161ca7ec76ffaca21bb5eb6cc1281a. Also the prefill CPU-tier overlay 2c533079afd3052fae4b667cfc9515dcbc9cdd44:contributor/vllm-p4d4-cluster-a-20261117/overlay-cpupin/vllm/v1/kv_offload/cpu/gpu_worker.py:46c9519fbfa7edcb4ed9fa6aaff7d7e5b64df60c68ea3dbafdf5ac9fea651108; the decode BF16 GEMM table, taken from the run directory's a4 tuning when present and otherwise from 2c533079afd3052fae4b667cfc9515dcbc9cdd44:contributor/vllm-pd-opt-20261123/gemm-tune/glm52_decode_bf16_tuned_gemm.csv:ab62f6cd8a4d98d48701038da9fc64ad9d002f1719875a3ff347865759f2dcf4; and `INFERA_VLLM_DP_ENGINE_LB=1`, an Infera engine switch from commit 4885756d5, which is not part of Infera main.

The topk-prod3 benchmark outputs (2c533079afd3052fae4b667cfc9515dcbc9cdd44:contributor/vllm-pd-opt-20261123/results/topk-prod3/) are not retained. That run's `triton_v` candidate was an earlier revision of vpd_triton_topk_decode.py and failed to compile, so the shipped final module does not rebuild it.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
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
- [014-longctx.out](content/items/artifacts/014-longctx.out)
- [015-window_tput.txt](content/items/artifacts/015-window_tput.txt)
- [016-kernel-dist-dp1.txt](content/items/artifacts/016-kernel-dist-dp1.txt)
- [017-score-a18-B.env](content/items/artifacts/017-score-a18-B.env)
- [018-config.txt](content/items/artifacts/018-config.txt)
- [019-gate.txt](content/items/artifacts/019-gate.txt)
- [020-probe-stats.out](content/items/artifacts/020-probe-stats.out)
- [021-longctx.out](content/items/artifacts/021-longctx.out)
- [022-shadow-lines.txt](content/items/artifacts/022-shadow-lines.txt)
- [023-score-a25-S.env](content/items/artifacts/023-score-a25-S.env)
- [024-gate_accept_fit.py](content/items/artifacts/024-gate_accept_fit.py)
- [025-gate_mix.py](content/items/artifacts/025-gate_mix.py)
- [026-test_topk_shadow.py](content/items/artifacts/026-test_topk_shadow.py)
- [027-bench_topk_prod.py](content/items/artifacts/027-bench_topk_prod.py)
- [028-score-a18-A.env](content/items/artifacts/028-score-a18-A.env)
- [029-score-a18-B.env](content/items/artifacts/029-score-a18-B.env)
- [030-score-a25-S.env](content/items/artifacts/030-score-a25-S.env)
- [031-fit-1124-1915.txt](content/items/artifacts/031-fit-1124-1915.txt)
- [032-agentx_conc104.json](content/items/artifacts/032-agentx_conc104.json)
- [033-score.txt](content/items/artifacts/033-score.txt)
- [034-engine-config.env](content/items/artifacts/034-engine-config.env)
- [035-prefill_usage.txt](content/items/artifacts/035-prefill_usage.txt)
- [036-hit_timeline.txt](content/items/artifacts/036-hit_timeline.txt)
- [037-ideal_hit.txt](content/items/artifacts/037-ideal_hit.txt)
- [038-render_and_stages.txt](content/items/artifacts/038-render_and_stages.txt)
- [039-samples_summary.txt](content/items/artifacts/039-samples_summary.txt)
- [040-ttft_breakdown.txt](content/items/artifacts/040-ttft_breakdown.txt)
- [041-window_tput.txt](content/items/artifacts/041-window_tput.txt)
- [042-decode_pressure.txt](content/items/artifacts/042-decode_pressure.txt)
- [043-dp_balance.txt](content/items/artifacts/043-dp_balance.txt)
- [044-agentx_conc104.json](content/items/artifacts/044-agentx_conc104.json)
- [045-score.txt](content/items/artifacts/045-score.txt)
- [046-engine-config.env](content/items/artifacts/046-engine-config.env)
- [047-prefill_usage.txt](content/items/artifacts/047-prefill_usage.txt)
- [048-hit_timeline.txt](content/items/artifacts/048-hit_timeline.txt)
- [049-ideal_hit.txt](content/items/artifacts/049-ideal_hit.txt)
- [050-render_and_stages.txt](content/items/artifacts/050-render_and_stages.txt)
- [051-samples_summary.txt](content/items/artifacts/051-samples_summary.txt)
- [052-ttft_breakdown.txt](content/items/artifacts/052-ttft_breakdown.txt)
- [053-window_tput.txt](content/items/artifacts/053-window_tput.txt)
- [054-decode_pressure.txt](content/items/artifacts/054-decode_pressure.txt)
- [055-dp_balance.txt](content/items/artifacts/055-dp_balance.txt)
- [056-vpd_triton_topk_decode.py](content/items/artifacts/056-vpd_triton_topk_decode.py)
- [057-make_tritontopk_overlay.py](content/items/artifacts/057-make_tritontopk_overlay.py)
- [058-test_tritontopk.py](content/items/artifacts/058-test_tritontopk.py)
- [059-p4d4-pair2.sh](content/items/artifacts/059-p4d4-pair2.sh)
- [060-overlay-build-test.txt](content/items/artifacts/060-overlay-build-test.txt)
- [061-kernel_dist.py](content/items/artifacts/061-kernel_dist.py)
- [062-gate_ok.py](content/items/artifacts/062-gate_ok.py)
- [063-vllm_triton_topk_decode.py](content/items/artifacts/063-vllm_triton_topk_decode.py)
