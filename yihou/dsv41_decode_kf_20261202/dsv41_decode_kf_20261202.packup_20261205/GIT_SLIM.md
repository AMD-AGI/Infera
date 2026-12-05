# What is committed to git vs kept outside (packup 20261205)

Same rule as `../dsv41_decode_kf_20261202.packup_20261204/GIT_SLIM.md` (also used by 04b), plus the two exclusions asked for
in this packup's brief (no files > 4 MB, no binaries) and one kit-specific exclusion:

- **Committed** (list: `GIT_SLIM_FILES.txt`, paths relative to this kit root):
  - every file outside `parts/*/results/` that is < 1 MiB and not a `.tgz`;
  - files under `parts/*/results/` that are < 200 KiB with extension .md/.csv/.json/.txt;
  - minus per-rank duplicates `*_rank_{1,2,3}*.json(l)` (rank 0 kept; none present here);
  - minus binaries (a NUL byte in the first 8 KiB: `.so`, git bundles, gzip logs, wheels, `.pyc`) and anything > 4 MB;
  - minus `parts/12_forge_overlay_e2e_0523/integration/nfs_overlays/overlay6_0523_idxoff/flydsl042/` (accidental partial
    duplicate of the NFS flydsl 0.4.2 tree; see `LARGE_FILES.md`).
  Generator: `python3 -I scripts/make_git_slim.py <kit root>` (stdlib, read-only except it rewrites `GIT_SLIM_FILES.txt`).
- **Not committed:** the rest of the full kit stays untracked in the local worktree
  `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261205/`.
  No NFS backup copy of this kit was made by this pass (04b had one at `/shared_nfs/yihou/dsv41_decode_kf/packup_backup_20261204b/`);
  making one is a lead decision.
- Files > 4 MB were never copied into the kit except inside the accidental flydsl042 copy; see `LARGE_FILES.md`.

## Numbers (generator run 2026-12-05 ~11:42Z; the byte count moves slightly when top-level text files are edited)
| set | files | bytes |
|---|---|---|
| full kit (incl. the accidental flydsl042 copy) | 5,590 | 397,130,220 (378.7 MiB) |
| full kit without the flydsl042 copy | 5,415 | 130,962,422 (124.9 MiB) |
| **slim (`GIT_SLIM_FILES.txt`)** | **4,482** | **56,123,127 (53.5 MiB)** |

Excluded by category (same run): binaries, results-rule files (logs, gzip D server logs, files >= 200 KiB, non-text
extensions), and the flydsl042 copy; binaries 214 files / 1.17 MiB, results-rule 719 files / 70.20 MiB, flydsl042 copy 175 files / 253.84 MiB.

## What the slim set contains that matters most to the user (kernels, integration, e2e reproduction)
- Kernel sources: `parts/12_*/kernels/src_as_overlaid/` (the 5 Forge runs as overlaid), `parts/12_*/kernels/topk/`
  (aiter main 826369e9a top-k), `parts/14_*/kernel_src_r3_heads/` (every round-3 HEAD), the KEEP patch series
  (`parts/12_*/kernels/r3_final_pack/patches/`, `parts/14_*/results/final_r3_20261204/patches/` - the bundles there are binary
  and stay untracked), the AKLR PR format-patches (`parts/13_*/patches/<op>/`).
- Integration: `parts/12_*/integration/` (INTEGRATION.md, the overlay dirs minus flydsl, local sources incl. `_it/`
  integration-test outputs of ab_overlay6 = 1,883 small files, ~0.55 MB).
- E2E reproduction: `parts/12_*/e2e/` (kit, GEM overlay sources, client kit), `parts/13_*/scripts/kit_20261205-085319/`.
- Results: pd tables, validate reports, small run-dir files, kfov hits, GitHub JSON.

## Known duplicates inside the slim set (kept; the lead may drop one at commit time)
- `parts/12_*/e2e/kit_20261205-085319/` == `parts/13_*/scripts/kit_20261205-085319/` (43 files, 554,718 B each).
- `parts/12_*/kernels/r3_final_pack/` == `parts/14_*/results/final_r3_20261204/` (text members).
- `parts/12_*/results/nfs_v3158/` overlaps `parts/13_*/results/nfs_results/results/crsuse2-m2m-v3-158/`.
