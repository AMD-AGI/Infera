# ASSETS: where each asset lives (top-level view; per-part detail in `parts/*/ASSETS.md`)

SINGLE = only one copy is known. Assets from before 08:00Z are in `../dsv41_decode_kf_20261202.packup_20261204/ASSETS.md`.

| asset | location(s) | copies | part |
|---|---|---|---|
| This kit | `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204b/` (untracked, ~32 MB) | SINGLE until committed or backed up | - |
| Previous kit | infera `626535bab` (slim), local dir `../dsv41_decode_kf_20261202.packup_20261204/`, NFS `packup_backup_20261204/` | 3 | - |
| KB handoffs, latest seals | local content dirs, local store `kb_handoffs_20261204/store`, knowledge-repo staging, PR branches #16-#20 | 4 | 7 |
| KB superseded seals (all v0; v1 of kf-campaign and worksets) | local `kb_handoffs_20261204/store` only (21.9 MB, untracked) | SINGLE | 7 |
| AKLR PR branches | fork dorado269/AKLR, local clones `/var/tmp/yihou/aklr_pr/<op>/AKLR`, bundle `aklr_20261204-151243.bundle` (local + NFS), `git format-patch` in part 8 | 4 | 8 |
| AKLR local merge refs `local/dsv41-all*` | `/var/tmp/yihou/aklr_node/mirror` (never pushed by design) plus the bundles (local + NFS) | 2-3 | 9 |
| Node kit | `/var/tmp/yihou/aklr_node/kit`, NFS snapshots `kit_*` (24), `parts/9_*/scripts/kit/` | 3 | 9 |
| v3-221 node-local results (A/B r3) | `/mnt/m2m_nobackup/yihou/aklr_node/results/` on v3-221 | SINGLE until `sync_results`; lost with the node if not synced | 9 |
| v3-136 measured schemas, `stages.txt` of nax2/nax3, older kit snapshots | crusoe NFS only | SINGLE | 8, 9 |
| Rebuilt Forge trees for the AKLR review | `/var/tmp/yihou/aklr_pr/review_scratch/` | SINGLE (rebuildable from the previous kit's patches) | 8 |
| Forge r3 engine repos (all KEEP history) | v3-194 `/mnt/m2m_nobackup/yihou/dsv41_decode_kf/forge/runs/<op>/engine` | SINGLE (NFS `forge_status_r3/live/` holds patches and bundles only) | 10 |
| Indexer capture chains | NFS `/shared_nfs/yihou/dsv41_decode_kf/kfcap_v3121/idx` (63 chains, 53 GB) | SINGLE | 10 |
| aiter-main topk tar | NFS `/shared_nfs/yihou/dsv41_decode_kf/round3/aiter_main_826369e9a_topk.tar` (sha256 `8f6cc01c...76e2`); copy in `parts/10_forge_r3/scripts/t3ab_inputs/` (16:01Z) | 2 | 10 |
| Assets backup | `/var/tmp/yihou/dsv41_decode_kf_assets_backup_20261204` (2.9 GB, local disk, not backed up); NFS originals exist | 2 | 11 |
| Pool util-scan snapshot 15:48Z | `parts/11_ops_incidents/results/` (the live file is overwritten every 8 minutes) | SINGLE | 11 |
| Narrative | `../mission.md`, `../coordination/team-polls.md`; copies in `spec/` | 2 | - |
