# Large files / directories NOT copied (user decides)

Crusoe NFS paths are reachable via `~/.claude/skills/machine-pool/scripts/spur_remote.sh '<cmd>'` (login node). Sizes
measured 2026-12-04 with `stat`/`du -sb`. Directories have no single sha256; size + file count + mtime are given.

| # | path | size | sha256 / id | why it matters |
|---|---|---|---|---|
| 1 | NFS `/shared_nfs/yihou/dsv41_decode_kf/forge_status_consolidated/final_r2_20261203/forge_results.tgz` | 27,380,019 B (mtime 2026-12-03 23:46:37Z) | `f47a198036891f43a543f497153c1acdc4ea1491470f2325832ff5c3a1056926` | Forge run outputs of all 5 campaigns (7215 entries: `runs/<op>/logs/forge.log`, anchor json, sealed `ws/` (workset.yaml, cases.json, gate.json, drivers), `engine/forge_experiments/` analysis + kernel traces). Only copy of the per-iteration Forge evidence and sealed worksets of round 2 (node dirs deleted 23:47Z). SINGLE COPY. |
| 2 | NFS `.../forge_status_consolidated/live/<op>/state/` (5 dirs) | indexer 4,411,136 B/180 f; mHC 6,846,190/340; MoE 12,766,734/378; GEMM 13,205,652/392; smla 4,955,287/244 (mtime 23:46Z) | dirs | Live-synced campaign state (anchor files, ANCHOR_* markers, engine snapshot, logs). Overlaps item 1 in content (not compared file by file) [GAP]. |
| 3 | NFS `.../final_r2_20261203/big_files_not_copied.txt` was copied (results/nfs_forge_status_consolidated/final_r2_20261203/); it lists what the pack itself skipped. | 264,232 B | copied | Index of files > pack limit left on the (now deleted) node. |
| 4 | NFS `/shared_nfs/yihou/dsv41_decode_kf/kfcap_v3121/` | 56,452,183,921 B, 71 files (mtime 2026-12-03 07:07:55Z) | dir (>2 GB: size + mtime only) | Captured real-AgentX MoE routing (`routing.pt` 391,589 B, v2 prefill-filtered) + 63 compacted indexer chains. Input data of the MoE and indexer worksets (staged node-local by r2_node_t3prof.sh step 6). Produced in round 1 capture (part 3). Second copy: none known [check part 3]. |
| 5 | NFS `/shared_nfs/yihou/dsv41_decode_kf/refs/aiter_main/` | 1,004,753,888 B, 16,989 files | git HEAD 826369e9ab3fd2a52a88239122901512c6e6262d | Arm C of the A-vs-C profile and a Forge read-only reference. Re-clonable from ROCm/aiter. |
| 6 | NFS `.../refs/aklr_clone/` | 107,347,929 B, 2,146 files | git HEAD 7ce3f9485b79de56f2b4a8a82c3aad0797a88839 | AKLR reference kernels cited in briefs. Re-clonable (AMD-AGI/AKLR). Local copy `research/aklr_clone`. |
| 7 | NFS `.../refs/DeepSelect/` | 1,206,027 B, 182 files | git HEAD e90f113014a2b8ad49082ecc4829c4511b1e9c13 | deepseek-ai/DeepSelect, indexer brief reference (user request 12-03). Re-clonable. |
| 8 | NFS `.../refs/round2_refs/` | 141,641,405 B, 734 files | brief *.md set hash equal to local (sha256 of `sha256sum *.md` = d9b5c62d...) | Mounted read-only into campaigns; the briefs are copied here, clones below are not. |
| 9 | local `yihou/dsv41_decode_kf_20261202/research/round2_refs/src_{gemm,mhc,smla}/aiter` | 34.9 / 32.3 / 34.2 MB (with src extras) | git HEAD 826369e9ab3f... (all three) | Sparse aiter main checkouts used for the refs notes. Small extracts (AKLR json/kernels, diffs, csv) copied to `research/round2_refs/src_extracts/`. |
| 10 | local `.../research/round2_refs/src_moe_aiter` | 35,014,386 B, 82 files | git HEAD 333b78da18bd339cea402181bb45133c7ca051c2 | aiter MoE reference checkout (MegaMoEV2 lineage per moe_refs.md). |
| 11 | local `.../research/round2_refs/src_moe_amdk` | 3,374,603 B, 255 files (git checkout dir, not copied as a whole) | git HEAD 5f73434f2bbd06931895be299a5d6d6fc329f71d | Inferact/amd-kernels MoE reference. |
| 12 | NFS `/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash` | ~476 GB (CHECKLIST.md) | not hashed | Model weights (shared, not ours). |
| 13 | NFS `/shared_nfs/yihou/dsv41_decode_kf/forge_status_campaigns/final_20261203/` | 37,717,640 B, 77 files | dir | Round-1 pack = BEST_FROM input of round 2 (patch 0001 of every series). Part 3 asset. |
