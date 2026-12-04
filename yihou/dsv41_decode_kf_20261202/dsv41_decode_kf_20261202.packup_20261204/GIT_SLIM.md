# What is committed to git vs kept outside (2026-12-04)

Per the user (2026-12-04): commit a slim subset of this packup; keep the rest in the local worktree and on NFS.

- Committed: every file outside `parts/*/results/` that is < 1 MiB and not a `.tgz`, plus `results/` files < 200 KiB with
  extension .md/.csv/.json/.txt, minus the per-rank duplicates `*_rank_{1,2,3}*.json(l)` (rank 0 kept). List: `GIT_SLIM_FILES.txt`.
- Not committed (full packup, 101 MB, 3,612 files) — two copies:
  1. local worktree: `yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204/` (untracked files);
  2. crusoe NFS: `/shared_nfs/yihou/dsv41_decode_kf/packup_backup_20261204/dsv41_decode_kf_20261202.packup_20261204/`.
- Files > 4 MB were never copied into the packup; see `LARGE_FILES.md` (path, size, sha256).
