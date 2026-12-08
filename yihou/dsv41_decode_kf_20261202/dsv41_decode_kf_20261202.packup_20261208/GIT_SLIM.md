# What is committed to git vs kept outside (packup 20261208)

Same rule as `../dsv41_decode_kf_20261202.packup_20261206/GIT_SLIM.md` (= packup_20261204 rule + no files > 4 MB, no binaries).
- **Committed** (list: `GIT_SLIM_FILES.txt`, paths relative to this kit root):
  - every file outside `parts/*/results/` that is < 1 MiB and not a `.tgz`;
  - files under `parts/*/results/` that are < 200 KiB with extension .md/.csv/.json/.txt;
  - minus per-rank duplicates `*_rank_{1,2,3}*.json(l)` (none here);
  - minus binaries (a NUL byte in the first 8 KiB) and anything > 4 MB.
  Generator: `python3 -I scripts/make_git_slim.py <kit root>` (stdlib; read-only except it rewrites `GIT_SLIM_FILES.txt`).
- **Not committed:** the rest stays untracked in the local worktree
  `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261208/`:
  part 18 `lanes/*.jsonl` + `*.log`, `ctr.log`, `dryrun_in_ctr.log`, `summarize.err` (also on
  `/perf_apps/yihou/dsv41_decode_kf/gemmps_kit_20261208-05*`), part 19 `results/v2_{pos,neg}.log`, part 20 snapshot `*.log`
  / `*.pid` / `*.sha256` (`force_pass_r13.log`, `prep/prep.log`, `pd/go_aln13.log`, ...; the NFS original stays on crusoe).
- No file in this kit is > 1 MiB (largest: two copies of a fused_moe schema JSON in `measured_rid6` / `measured_merged`,
  507,966 bytes each; `parts/19_gemm_aklr_options/patches/a_bshuf.diff` 216,838 bytes). No binaries. The > 4 MB item (forge2's Triton cache, 3.8 MB of `.hsaco`/`.llir`/`.source`) is
  referenced by path + sha256 only (`parts/19_gemm_aklr_options/isa/cache_files.sha256`).

Consequence: recomputing the part 18 tables needs the lanes (full kit or /perf_apps); part 20 has no tables yet.
The slim set is larger than 0206's (2.72 MiB) mainly because of the three measured schema dirs of part 20
(`measured_rid6`, `measured_merged` ~1.7 MB each, `measured_force` ~0.6 MB, needed to re-run the dispatch simulation) and
part 19's ISA dumps (1.2 MB).

## Numbers (generator run at pack time, 2026-12-08)
| set | files | bytes |
|---|---|---|
| full kit | 263 | 8489670 (8.10 MiB) |
| **slim (`GIT_SLIM_FILES.txt`)** | **228** | **7467900 (7.12 MiB)** |
Excluded: results-rule 35 files / 0.97 MiB, rank duplicates 0, binaries 0, tgz 0.

Secret scan (`scripts/secret_scan.sh .`, 2026-12-08): brief pattern 0 files, wide pattern 0 files.
