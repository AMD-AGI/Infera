# What is committed to git vs kept outside (packup 20261206)

Same rule as `../dsv41_decode_kf_20261202.packup_20261205/GIT_SLIM.md` (itself = packup_20261204 rule + no files > 4 MB,
no binaries); its kit-specific flydsl042 exclusion has no target here and was dropped from the generator.
- **Committed** (list: `GIT_SLIM_FILES.txt`, paths relative to this kit root):
  - every file outside `parts/*/results/` that is < 1 MiB and not a `.tgz`;
  - files under `parts/*/results/` that are < 200 KiB with extension .md/.csv/.json/.txt;
  - minus per-rank duplicates `*_rank_{1,2,3}*.json(l)` (rank 0 kept);
  - minus binaries (a NUL byte in the first 8 KiB) and anything > 4 MB.
  Generator: `python3 -I scripts/make_git_slim.py <kit root>` (stdlib; read-only except it rewrites `GIT_SLIM_FILES.txt`).
- **Not committed:** the rest stays untracked in the local worktree
  `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261206/`, and
  the part 16 results also remain on `/perf_apps/yihou/dsv41_decode_kf/round3_oai/{t3ab_r3o,t3loo_r3n}` (source of the copy).
- No file in this kit is > 4 MB (largest: `r3_t3ab.log` 2.84 MB and two `build_topk_main.log` copies 2.83 MB, all excluded by
  the results rule). No binaries.

Consequence: the slim set keeps tables, per-run `result_yihou.json` / `config_yihou.json` / `launch_status.json` /
`versions.json` / `env.json` / kfov JSON / `check_hits.json`, all scripts and overlay reference files, but NOT
`steps_yihou.jsonl` (extension rule) or `runtime.log`; recomputing the part 16 tables needs the full kit or `/perf_apps`.

## Numbers (generator run at pack time, 2026-12-06)
| set | files | bytes |
|---|---|---|
| full kit | 1696 | 20762404 (19.80 MiB) |
| **slim (`GIT_SLIM_FILES.txt`)** | **1323** | **2848425 (2.72 MiB)** |
Excluded: results-rule 313 files / 15.06 MiB, rank duplicates 60 files / 2.03 MiB, binaries 0, tgz 0.

Secret scan (`scripts/secret_scan.sh .`, 2026-12-06): brief pattern 0 files, wide pattern 0 files.
