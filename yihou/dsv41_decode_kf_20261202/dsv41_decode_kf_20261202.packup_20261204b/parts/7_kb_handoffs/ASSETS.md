# ASSETS - where each asset lives

| asset | location(s) | copies | single-copy? |
|---|---|---|---|
| 5 handoff content dirs (final) | `kb_handoffs_20261204/<name>/content` (local); `store/.../v<latest>/content`; KB `yihou/staging/handoffs/<name>/content` (main); PR branches `release/yihou-handoff-<name>` | 4 | no |
| sealed store v0/v1/v2 (all versions) | `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/kb_handoffs_20261204/store` (21.9 MB, untracked in infera) | 1 for v0, v1 of kf-campaign/worksets (superseded); latest = 3+ | YES for superseded versions (v0 x5, v1 kf-campaign, v1 worksets) - local untracked dir only |
| `routing.pt` (391,589 B) | store worksets v0/v1 content; NFS `${NFS_ROOT}/dsv41_decode_kf/kfcap_v3121/routing.pt`; full untracked packup | 3+ | no (NFS copy not re-checked at this packup) |
| REVIEW.md | `kb_handoffs_20261204/REVIEW.md`; copy in `results/` | 2 | no |
| seal manifests/validation | store; copies in `results/store_seals/` | 2 | no |
| PR metadata | GitHub; `results/prs/` | 2 | no |
| `kb_backup.sh` | `/var/tmp/yihou/kb_backup.sh`; `scripts/kb_backup.yihou.sh` | 2 | no |
| backup invocations for 4 of 5 handoffs | lost (file overwritten); parameters recoverable from staging META | 0 | lost |
| fix-workflow transcripts (wye30ciuy, woiai0we4) | Claude Code session history only (not located on disk) | ? | unknown |
| astk tool | infera main checkout `/home/yihou/dev/git.16-19/infera` (962845a65) | git | no |
