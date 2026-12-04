# Large / not-copied assets (part 8)

Nothing > 1 MB was copied into this part (largest file: moe patch 0002, 518 KB). Not copied:

| abs path | size | sha256 / identity | why not copied |
|---|---|---|---|
| `/var/tmp/yihou/aklr_pr/` (5 op workdirs: AKLR clones, venvs, sglang 0.5.23 sources, caches) | 18 GB total; each `<op>/AKLR` ~210 MB | clones identified by branch head: mhc `753e54610`, gemm `bdd656697`, smla `185aab284`, moe `091875f20`, indexer `d37381b04` (all == fork `dorado269/AKLR` `dsv41-decode-<op>`, `git ls-remote` 15:48Z) | size; commits are fully reproduced by `patches/` and live on the fork |
| `/var/tmp/yihou/aklr_node/aklr_20261204-151243.bundle` (also on crusoe `/shared_nfs/yihou/aklr_node_20261204/src/`, = `LATEST`) | 56,141,637 B | `de7c3ce87fc86b7e07c2443da1fe5175a57157de6e4b5c5ba7e38729e04202f4` (local copy) | size; git bundle of the mirror incl. `local/dsv41-all` `c5d8d2ae6` (heads in `results/bundle_20261204-151243.heads`) |
| older bundles `aklr_20261204-{101611,101755,111048,111901,143801,151122}.bundle` (local + NFS) | ~55.5-56.1 MB each | not hashed | superseded by 151243 |
| `/var/tmp/yihou/aklr_node/mirror` (bare mirror), `merge_wt_*` worktrees | not measured | `local/dsv41-all-20261204-151211` = `c5d8d2ae6` | rebuildable with `merge_all.sh` |
| crusoe `/shared_nfs/yihou/aklr_node_20261204/results/crsuse2-m2m-v3-136/validate/**/validation-report/schemas/` | ~4 MB total (largest JSON 507,761 B) | not hashed | measured-schema write-backs of superseded validate rounds; the current round's schemas are copied in `results/validate_v3-221/` |
