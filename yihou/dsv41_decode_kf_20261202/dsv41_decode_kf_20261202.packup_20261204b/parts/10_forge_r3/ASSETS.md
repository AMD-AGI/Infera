# ASSETS - where each round-3 asset lives

| asset | location(s) | copy in this part | single copy? |
|---|---|---|---|
| round-3 kit | local `yihou/dsv41_decode_kf_20261202/forge/kit_r3`; crusoe NFS `/shared_nfs/yihou/dsv41_decode_kf/forge_kit_r3/kit` | `scripts/kit_r3/` (no local_test) | no |
| ab_overlay6 | local `forge/ab_overlay6`; NFS `/shared_nfs/yihou/dsv41_decode_kf/round3/ab_overlay6` | `scripts/ab_overlay6/` | no |
| round-3 briefs | local `research/round3_refs/*_FORGE_BRIEF.md`; NFS `/shared_nfs/yihou/dsv41_decode_kf/refs/round3_refs/` | `refs_briefs/` | no |
| round-2 Forge results (brief input) | local `research/round3_refs/r2_forge_results/` (117 MB) | not copied (reference) | local copy only known here; prev kit part 4 covers the r2 pack |
| BEST_FROM pack | NFS `/shared_nfs/yihou/dsv41_decode_kf/forge_status_consolidated/final_r2_20261203` | not copied | see prev kit part 4 |
| capture data kfcap_v3121 | NFS `/shared_nfs/yihou/dsv41_decode_kf/kfcap_v3121` (routing.pt + 63 idx chains, 53 GB) | not copied | idx chains: NFS copy only known (SINGLE COPY as far as checked) |
| topk build source tar | NFS `/shared_nfs/yihou/dsv41_decode_kf/round3/aiter_main_826369e9a_topk.tar` | copied into `scripts/t3ab_inputs/` (16:01Z, sha256 equal) | 2 copies (NFS + this kit) |
| live Forge state per op | node-local `/mnt/m2m_nobackup/yihou/dsv41_decode_kf/forge/runs/<op>/engine` (v3-194); NFS mirror `forge_status_r3/live/<op>` (ctr_sync.sh, ~10 min) | `results/nfs_forge_status_r3/live/` (snapshot 15:48Z) | node-local engine git repos are the only full copy until the final pack; NFS live holds patches + bundle |
| sealed re-measure JSONs | NFS `forge_status_r3/remeasure/` | `results/nfs_forge_status_r3/remeasure/` | no |
| Forge gateway secret | crusoe NFS home `~/.yihou_forge.env` (0600); local source `yihou/dsv41_kf_20261120/.secrets/forge.env` | names only (prev kit secrets.md) | - |
