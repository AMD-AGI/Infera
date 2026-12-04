# Assets: where each lives (single-copy flags)

| asset | location(s) | copies | single-copy? |
|---|---|---|---|
| 5 PR branches (commits) | fork `github.com/dorado269/AKLR` `dsv41-decode-<op>`; local clones `/var/tmp/yihou/aklr_pr/<op>/AKLR`; bundle 151243 (local + crusoe NFS); `patches/` here | 4 | no |
| PR bodies | GitHub PRs #510-#514; `/var/tmp/yihou/aklr_pr/<op>/PR_BODY*.md`; `patches/<op>/` here | 3 | no |
| Issue #509 text | GitHub; `results/github/issue_509.json` | 2 | no |
| REVIEW.md (review + re-review) | `/var/tmp/yihou/aklr_pr/REVIEW.md`; `patches/REVIEW.md` | 2 | no (local disk only before this packup) |
| review AST tools + rebuilt Forge trees | `/var/tmp/yihou/aklr_pr/review_scratch/` (tools copied to `scripts/porting/review/`; trees + extracted schemas not copied) | 1 for trees | **yes** (trees rebuildable from previous kit's `final_r2_20261203/patches`) |
| porting scripts (schema generators, checkers) | `/var/tmp/yihou/aklr_pr/<op>/{scripts,tools}`; `scripts/porting/` | 2 | no |
| CPU check logs | `/var/tmp/yihou/aklr_pr/<op>/...`; `results/cpu_checks/` | 2 | no |
| research docs | `yihou/dsv41_decode_kf_20261202/research/aklr_submit/` (infera worktree, untracked at packup time); `research/` here | 2 | no |
| node kit | `/var/tmp/yihou/aklr_node/kit` (live), crusoe NFS kit snapshots `/shared_nfs/yihou/aklr_node_20261204/`; subset in `scripts/node_kit_subset/` | 2+ | no |
| combined merge `c5d8d2ae6` | `/var/tmp/yihou/aklr_node/mirror` + `merge_wt_20261204-151211`; bundle 151243 (local + NFS) | 3 | no (merge commit sha not reproducible bit-for-bit; tree is) |
| GPU validate v3-221 report + measured schemas | crusoe NFS `/shared_nfs/yihou/aklr_node_20261204/results/crsuse2-m2m-v3-221/validate/all.pr.20261204-151909`; node-local `/mnt/m2m_nobackup/yihou/aklr_node/results/`; `results/validate_v3-221/` | 3 | no |
| GPU validate v3-136 reports | crusoe NFS `.../results/crsuse2-m2m-v3-136/validate/`; `results/validate_v3-136/` (schemas excluded) | 2 (schemas 1) | schemas: **yes** (NFS only) |
| c320 A/B results (in progress) | node v3-221 `/mnt/m2m_nobackup/yihou/aklr_node/results/pd/` -> NFS sync | 1 until synced | **yes, pending** (node-local disk; see STATUS.md) |
