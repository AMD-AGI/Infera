# Pointer: artifacts of the fused-indexer KF campaign not copied here

Repository: Infera, `agent_sys/kernel_registry`, GLM-5.2 catalog (Infera PR #221, open as of 2026-11-02; a redacted
derivative exists in a follow-up worktree that renames the overlay package to `infera_kernels` and switches to
`INFERA_KERNEL_*`). Paths below are relative to `catalogs/glm52/`.

| artifact | path | sha256 (prefix) | note |
|---|---|---|---|
| pristine kernel (production gfx950 fused indexer extracted into one file, 4 HIP sources as strings) | `payload/tasks/fused_indexer/fused_indexer_kernel.pristine.py` | 2641730c | 85,472 B |
| driver (historical oracle) | `payload/tasks/fused_indexer/driver.py` | 1680a017 | copied (desensitized) as `task/driver.py` |
| graph harness | `payload/tasks/fused_indexer/graph_harness.py` | 2f71fe2c | copied as `task/graph_harness.py` |
| program.md | `payload/tasks/fused_indexer/program.md` | 9e6071d0 | copied (desensitized) |
| iter 4 source (integrated) | `payload/campaigns/fused_indexer/sources/1748c11c2af4fde85a269aa41d98c96f605f5d40.py` | dc298ecf | = pristine + `fused_indexer.kf-iter4-1748c11c.forge.patch` |
| iter 8 source | `payload/campaigns/fused_indexer/sources/7e345e35acd62d2752e634c93aeec18a9d28d80b.py` | 7237cd62 | adds `logits_cfg`: 3-row sibling groups for 12 < rows < 36 (multiples of 6) |
| iter 10 source (campaign best, not integrated) | `payload/campaigns/fused_indexer/sources/8dcc5a11db7a326a25a95f0850820149a31307da.py` | 6a33ebc9 | barrier-free wave-ballot top-k rank; still `SIBLING_ROWS = 6` |
| iter 10 patch (pristine -> iter 10) | `payload/campaigns/fused_indexer/best/iter_010/forge.patch` | 4f51ecd3 | 1,010 lines, 48 KB |
| per-iteration KF records | `payload/campaigns/fused_indexer/best/iter_00{1,2,3,4,8}/`, `iter_010/` (`publication.json`, `benchmark.json`, `validation.txt`, `forge.patch`) | | `validation.txt`: "Full suite: PASS SNR=100.0dB / Verdict: ALL PASSED" |
| campaign config / result / experience | `payload/campaigns/fused_indexer/{campaign_config.json, best_result.json, forge_result.json, experience.jsonl, 3f4235fe.json, c26680d9.json}` | | segment records carry start/end times and LLM cost |
| kernel record | `kernels/fused_indexer/kernel.json` | | versions with parents, integration/activation/rollback, limitations |
| run records | `runs/kf-fused_indexer-iter0{01,02,03,04,08,10}.json`, `runs/target-v0522-fused_indexer.json`, `runs/e2e-kfc1-A{1,2}.json`, `runs/e2e-llr22-c80.json`, `runs/e2e-llr42-c104.json` | | e2e records carry `activation` (`not_confirmed` for llr22, `confirmed` for llr42) and confounders |
| overlay with the module-path alias | `payload/evidence/glm52.llrepro-garblefree-sweep.packup_20261028/kfov_fused/__init__.py` | 80d99df7 | excerpt here: `overlay_fused_indexer_excerpt.py` |

Upstream form: sgl-project/sglang PR #47276 (gfx950 fused indexer logits + top-k, opened 2026-10-29). It is NOT
the KF kernel verbatim: it keeps main's `logits_hist_m`, adds KF's per-row kernel as `logits_hist_s` (used for <= 24
rows only) and the grouped kernel as `logits_hist_grp`, and passes rows-per-request from the host
(`rows // forward_batch.batch_size` on TARGET_VERIFY). Overlaps open PR #45307 (KV-page sharing across MTP rows for
<= 18 rows at >= 96k).
