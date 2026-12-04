# Assets of part 5 (where they live; second copy?)

| asset | local (workspace) | crusoe NFS | in this part | copies |
|---|---|---|---|---|
| overlay5 code (sitecustomize, _ov_*.py, check_hits, smoke_kfov5, RUNPLAN) | forge/ab_overlay5/ (untracked in git HEAD 02a3ff5f8) | round2/ab_overlay5_stage/ (sha256-identical, results/nfs_stage_sha256_vs_local.txt) | scripts/overlay5, source_docs | 3 |
| topk build kit (build_topk_main.sh, manifest, smoke_topk_main, BUILD_NOTE, test_ov_topk) | forge/ab_overlay5/ | round2/ab_overlay5_topk/ (identical) | scripts/overlay5, source_docs | 3 |
| tests (test_ov_*.py, test_sitecustomize5.py, mut_check.py, _moe_fake_pkg, _gemm_recon), tools/ | forge/ab_overlay5/ | tools/ only in stage | scripts/overlay5 | tests: 2 (local + this part) |
| REVIEW_1.md, REVIEW_2.md, HITS_EXPECTED.md | forge/ab_overlay5/ | not found on NFS | source_docs | 2 (both local, same disk) |
| 5 round-2 checkouts root_r2/src + rebuild_report.json | forge/ab_overlay5/root_r2 | round2/ab_overlay5_stage/root_r2 | scripts/overlay5/root_r2 | 3; also re-derivable from final_r2 patches |
| Forge round-2 patches (input to rebuild_src.py) | forge/final_r2_20261203 | forge_status_consolidated/final_r2_20261203 (28 MB) | no (other part) | 2 |
| aiter main 826369e9a source | forge/ab_overlay5/ref/aiter_main_826369e9a | refs/aiter_main | no (LARGE_FILES) | 2 + upstream git |
| built topk .so module_moe_topk_kfmain.so | - | - | - | 0: LOST with node cleanup; rebuildable |
| node scripts yihou_n182_*.sh | - | node/ | scripts/node_n182 | 2 |
| tool3 kit kit_t3.tgz, ab_seq_v2.sh | forge/kit/round2/ab_seq_v2.sh | round2/kit_t3.tgz, forge_kit/kit/round2 | scripts/ | 3 |
| r5 results (ab_table_r5.md, 30 run dirs, n182_*.log) | - (not in workspace before this pack) | t3_abc_20261203/v3182_r5 | results/nfs_v3182_r5 | 2 |
| topk build/smoke logs | - | node/n182_topk_*.out | results/node_logs (build2 log not copied) | build try 1 + smoke: 2; build2 log: 1 (NFS only) |

Single-copy / at-risk:
- REVIEW_1/2 and HITS_EXPECTED: only on the local workspace disk (now also in this part, same disk). No NFS copy.
- n182_topk_build2.out: NFS only (2.8 MB, see LARGE_FILES).
- Local overlay5 files are untracked in git (not in HEAD 02a3ff5f8); a commit of this pack would be the first versioned copy.
- The built topk .so has no copy anywhere.
Credentials needed: crusoe/spur ssh login (via machine-pool spur_remote.sh); no API tokens are used by these scripts.
