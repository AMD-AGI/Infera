# Part 10 - KernelForge round 3 (IN PROGRESS, snapshot 2026-12-04T15:48Z)

**Ran:** 2026-12-04 09:36Z -> (running; Forge budget 10 h per campaign, node lease ~20:54Z)
**Node:** crusoe `crsuse2-m2m-v3-194`, spur job 383145 (granted 09:20Z, mission.md). Driver: teammate forge2.
**Status:** IN PROGRESS. Read `STATUS.md` first (per-op best so far, open observations, where pending results land).

## Goal
Round 3 of the per-op KernelForge campaigns for the DSv4.1-Flash D-engine decode step (mission: >= 2x on the top decode
kernels; hand-off bar to e2e A/B = 1.5x per op). Each campaign starts from its round-2 best HEAD
(`BEST_FROM=/shared_nfs/yihou/dsv41_decode_kf/forge_status_consolidated/final_r2_20261203`), one node, all 5 ops
(`NODE_ROLE=consolidated`: GEMM/smla/mHC/MoE/indexer on GPUs 0/1/2/4/5, sealed re-measure GPU 3, gpu-burn 6-7),
`MAX_HOURS=10`, model `Claude-Opus-5.5[1m]`, KB AKLR `kernel-optimization-book` (setup.txt: hyperloom 7d51b4af, aklr 3e4ed985).
Per-op round-3 briefs: `refs_briefs/*_FORGE_BRIEF.md`. After Forge: tool3 decode-step A/B with `ab_overlay6` (`r3_t3ab.sh`).

Everything before 2026-12-04 ~08:00Z (rounds 1-2, overlay5 A/B, e2e c320, tools): previous kit
`../../../dsv41_decode_kf_20261202.packup_20261204/` (committed slim in infera 626535bab), especially `parts/4_forge_r2/`.

## Result so far (sealed re-measure, cumulative vs production, bin S / bin M)
| op | round 2 best (prev kit) | round 3 best so far | 2x |
|---|---|---|---|
| mHC boundary | 1.784 / 1.756 | 2870e64: 1.998 / 1.926 | not reached |
| sparse MLA | 1.448 / 1.534 | 442c518: 1.479 / 1.570 | no |
| dense MXFP8 GEMM | 1.145 / 1.166 | ddd1583: 1.163 / 1.179 | no |
| routed MoE | 1.156 / 1.140 | no campaign iteration (WAIT_DATA) | - |
| DSA indexer | 1.224 / 1.316 | no campaign iteration (WAIT_DATA) | - |
These are op-level numbers only; no e2e or tool3 number exists for round 3 yet.

## Folder map
- `STATUS.md` - live status, per-op best, open observations, pending items and their NFS landing paths
- `REPRODUCE.md` - how to resume/refresh this part, and how to rerun round 3 from scratch
- `scripts/kit_r3/` - the round-3 campaign kit (copy of `forge/kit_r3`, no `local_test/`, no `__pycache__`)
- `scripts/t3ab_inputs/` - ab_table.py, kit_t3.tgz, aiter-main topk tar (inputs of `r3_t3ab.sh`, sha256 equal to NFS)
- `scripts/ab_overlay6/` - the tool3/e2e overlay used for the round-3 A/B (copy of `forge/ab_overlay6`, incl. its unit-test `_it/` outputs)
- `refs_briefs/` - the 5 round-3 Forge briefs (copy of `research/round3_refs/*_FORGE_BRIEF.md`)
- `patches/` - kit round-2 -> round-3 diff; pointer to the live Forge patch series
- `results/nfs_forge_status_r3/` - small files pulled from crusoe NFS `forge_status_r3/` at 15:48Z
- `results/per_op_best_20261204T1548Z.md` - all re-measure lines + KEEP/REVERT lines + patch logs
- `notes.md`, `ASSETS.md`, `LARGE_FILES.md`
