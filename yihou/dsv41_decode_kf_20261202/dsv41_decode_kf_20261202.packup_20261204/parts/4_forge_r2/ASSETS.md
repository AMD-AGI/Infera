# Assets of part 4 and where they live (checked 2026-12-04)

`WS` = `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202`, `N` = crusoe NFS
`/shared_nfs/yihou/dsv41_decode_kf`. The node-local copies on v3-233 (`/mnt/m2m_nobackup/yihou/dsv41_decode_kf`) were
deleted at 23:47:20Z (node/r2_clean.log) - none of the assets below exist there anymore.

| asset | locations now | copies | flag |
|---|---|---|---|
| Per-engine format-patch series + bundles + README (KEY) | (1) this part `patches/`; (2) `WS/forge/final_r2_20261203/forge_status_consolidated/final_r2_20261203/`; (3) `N/forge_status_consolidated/final_r2_20261203/{patches,bundles}`; (4) `N/forge_status_consolidated/live/<op>/{patches,*.bundle}` (live sync, not compared byte by byte) | 3-4 | (1)-(3) sha256 identical |
| Forge run outputs tarball `forge_results.tgz` (logs, sealed ws, forge_experiments) | `N/forge_status_consolidated/final_r2_20261203/forge_results.tgz` only | 1 | SINGLE COPY (27 MB; LARGE_FILES #1) |
| Live state dirs `live/<op>/state` | `N/forge_status_consolidated/live/` only | 1 | SINGLE COPY (overlap with tgz unverified) |
| Per-commit sealed re-measures (REMEASURE.log + 52 json) | this part `results/nfs_forge_status_consolidated/remeasure/`; `N/forge_status_consolidated/remeasure/` | 2 | local workspace has only REMEASURE.log |
| Final re-measures (FINAL.log + 5 json) | this part `results/remeasure_final/`; `WS/forge/final_r2_20261203/forge_status_consolidated/remeasure_final/`; `N/.../remeasure_final/` | 3 | |
| STATUS.md / brief_say.log / anchors / phase.txt / routing_stats.md | this part `results/nfs_forge_status_consolidated/`; `N/forge_status_consolidated/` | 2 | |
| tool3 A/B round 2 (ab_table_abr2.md, per-run result/config/steps/kfov, overlay4_src, sitecustomize) | this part `results/t3_r2_ab/`; `N/t3_abc_20261203/r2_ab/`; table also in `WS/forge/final_r2_20261203/` | 2 | runtime.log of these runs was not synced by r2_clean (only result/config/steps/kfov) [GAP] |
| overlay4 sitecustomize + smoke | this part `scripts/ab_overlay4/`; `WS/forge/ab_overlay4/`; `N/node/yihou_ov4files.tgz`; `N/t3_abc_20261203/r2_ab/sitecustomize.py` | 4 | identical |
| A-vs-C profile redo (valid): tables + per-arm dirs incl. 4 rank traces each | this part `results/r2_profile_redo/`; `N/t3_abc_20261203/r2_profile_redo/`; tables also `WS/forge/final_r2_20261203/t3_abc_20261203/r2_profile_redo/` | 2 (traces), 3 (tables) | |
| A-vs-C first profile (INVALID arm C) tables/logs | this part `results/r2_profile_first_invalid/`; `N/t3_abc_20261203/r2_profile/` (per-arm dirs 2.7 MB each not copied) | 2 | kept for the incident record only |
| Round-2 scripts (kit/round2) | this part `scripts/kit_round2/`; `WS/forge/kit/round2/`; partly `N/forge_kit/kit/round2/` (5 of 10) and `N/node/yihou_*` (node copies that ran) | 2-3 | |
| Kit (launch_all, node/, wrapup/, build/, stage/, tests/) at KIT_VERSION 02a3ff5f8 | this part `scripts/kit_core/`; `WS/forge/kit/`; `N/forge_kit/kit/` | 3 | `WS` has 0 git-tracked files (untracked in infera dev/yihou/dsv41 as of 2026-12-04) |
| tool3 kit tarball `kit_t3.tgz` | this part `scripts/nfs_node/kit_t3.tgz` (= `N/round2/kit_t3.tgz`); `N/node/yihou_kit_t3.tgz` is a DIFFERENT earlier build (sha differs) | 2 | |
| Round-2 briefs + refs/review notes | this part `research/round2_refs/`; `WS/research/round2_refs/`; `N/refs/round2_refs/` | 3 | |
| Reference clones (aiter main, AKLR, DeepSelect, amd-kernels, src_*) | `N/refs/*`, `WS/research/round2_refs/src_*`, `WS/research/aklr_clone` | 1-2 | all re-clonable from public/upstream git at the recorded SHAs |
| Capture data kfcap_v3121 (53 GB) | `N/kfcap_v3121/` only | 1 | SINGLE COPY (part 3 asset; required to re-run MoE/indexer) |
| Round-1 pack (BEST_FROM) | `N/forge_status_campaigns/final_20261203/`; `WS/forge/final_20261203/` | 2 | part 3 asset |
| Gateway secret file `~/.yihou_forge.env` | crusoe NFS home (0600); local `yihou/dsv41_kf_20261120/.secrets/forge.env` | 2 | not copied (secret) |

Side effect of this pack-up (outside the part dir): `/tmp/yihou_p4_nfs.sha` (66 lines of sha256 of the NFS pack, used for
the identity check) was written to local /tmp by mistake; left in place (no deletion outside yihou dirs).
