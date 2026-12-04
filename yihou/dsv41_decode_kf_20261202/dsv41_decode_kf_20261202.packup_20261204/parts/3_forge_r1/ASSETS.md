# ASSETS: part 3 (Forge round 1)

W = `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202` (dev host a16-19; untracked in git at
pack time - `git status` shows the whole task dir as `??`, so "local" means one disk, no git history).
N = crusoe NFS `/shared_nfs/yihou/dsv41_decode_kf`. "part" = this directory. Copies counted at pack time 2026-12-04.

| asset | where now | copies | flag |
|---|---|---|---|
| Round-1 final patches + bundles (5 engines) | N `forge_status_campaigns/final_20261203/{patches,bundles}`; W `forge/final_20261203/final_20261203/`; part `patches/` | 3 (sha256-equal N vs part) | ok |
| FINAL.log + per-HEAD json | N `forge_status_campaigns/remeasure_final/`; W `forge/final_20261203/remeasure_final/`; part `results/remeasure_final/` | 3 | ok |
| REMEASURE.log (all KEEP re-measures) + per-commit json | N `forge_status_campaigns/remeasure/`; W `forge/final_20261203/remeasure/REMEASURE.log` (log only); part `results/remeasure/` + `results/nfs_status/forge_status_campaigns/remeasure/` | 3 (json: 2) | ok |
| forge_results.tgz (round-1 Forge configs/events/notes from node $FR) | N `forge_status_campaigns/final_20261203/forge_results.tgz` only | 1 | SINGLE COPY (node originals deleted) |
| Live KEEP sync state (ws/engine snapshots per op) | N `forge_status_campaigns/live/` (39.8 MB); small files in part `results/nfs_status/forge_status_campaigns/live_small/` | 1 full + partial | SINGLE COPY for state/engine, state/ws |
| kfcap routing.pt (v2, leak-free) + routing_v1_prefillleak.pt + stats | N `kfcap_v3121/`; part `results/kfcap/` | 2 | ok |
| kfcap indexer chains (63 files, 56.4 GB) | N `kfcap_v3121/idx/` only (node copies on v3-121/v3-233 deleted at cleanup) | 1 | SINGLE COPY; recapture costs a node + ~1.5 h |
| kfcap.log (1.16 MB) | N `kfcap_v3121/logs/kfcap.log` only | 1 | SINGLE COPY (run2/run3 logs + engine json copied to part) |
| kfcap PROVENANCE / phase / stats | N `forge_status_capture/kfcap/`; part `results/nfs_status/forge_status_capture/kfcap/` | 2 | PROVENANCE ends with a Python IndexError (script tail failed after the chain table) |
| Campaign kit (scripts, worksets, briefs, capture) | W `forge/kit/` (15:07Z version); N `forge_kit/` (15:07Z staged); part `scripts/kit/` | 3 | round-1 exact bytes not preserved (notes N1) |
| Workset template v2 + review | W `prep/WORKSET_TEMPLATE.v2.md`, `prep/REVIEW_workset.md`; part `spec/` | 2 | ok |
| First `forge` agent staging (superseded) | W `forge/{build,stage,node,img_src}`; N `forge/` | 2 | not copied (superseded by kit) |
| Image source extract (make_ws.py input) | W `forge/img_src` (76 MB); N `forge/img_src` (158 MB, larger tree) | 2 | regenerable from the image digest |
| aiter 581579ab checkout (make_ws.py AITER_FULL) | W `prep/aiter_src` | 1 local | belongs to prep part; regenerable from GitHub ROCm/aiter |
| KB option A sources | W `forge/src/aklr` (AKLR 3e4ed985), `forge/src/hyperloom` (7d51b4af); N `forge_kit/src`, `forge/src` | 2 + upstream | commits recorded only (task rule) |
| KB option B sources (unused) | W `forge/kit/local_test/preflight/sources/` | 1 + upstream | regenerable |
| tool3 A/B/C iteration dirs (15 runs incl. failed abc first pass) | N `t3_abc_20261203/iterations/`; W `forge/t3_abc_20261203/iterations/` (3 small files per run only); part `results/t3_abc/iterations_nfs_full/` (full) | 2 full | ok |
| A/B/C runners + table | W `forge/t3_abc_20261203/`; N `t3_abc_20261203/`; part `scripts/t3_abc/`, `results/t3_abc/` | 3 | ok |
| Arm-B overlay that ran (`ab_overlay2`) | N `t3_abc_20261203/ab_overlay2_kit/` (+caches); part `scripts/overlays/ab_overlay2_kit_nfs/` (code only) | 2 (code) | W `forge/ab_overlay` (12:32Z) is an EARLIER build: same sitecustomize.py, but COMMITs mHC e2964cf / smla 3c7b36c / GEMM 264bf67 / indexer 268ce51 vs the run copy mHC bd6b9b8 / smla 84a287a / GEMM 264bf67 (no indexer). Use ab_overlay2_kit_nfs to reproduce arm B |
| Arm-C aiter main 826369e9a + flydsl 0.5.5 tree | node `/cache/aiter_main`, `/cache/pyov_c` (deleted with node); refs on N `refs/` (1.2 GB, not inspected for this part) | ? | GAP: round-1 C tree location after cleanup not verified |
| Launch / setup logs (dev host) | W `forge/kit/local_test/*.log`; part `scripts/kit_local_logs/` | 2 | ok |
| Node setup record (Forge/AKLR commits, claude CLI 2.1.335, gateway OK) | N `forge_status_campaigns/setup.txt`, `forge_status/setup.txt`; part `results/nfs_status/` | 2 | ok |
| Gateway secrets file | crusoe NFS home `~/.yihou_forge.env` (0600); local `yihou/dsv41_kf_20261120/.secrets/forge.env` | 2 | names only; never copied |

Pack-up side effects: stray file outside the part, created by this step and left in place:
`/tmp/yihou_p3_idx_list.txt` (content copied to `large_manifest/kfcap_idx_size_mtime.txt`). Empty directory
`notes_src/` in this part was created by mistake (empty); removed with rmdir on 2026-12-04 (fix F14).
