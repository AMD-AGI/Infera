# LARGE_FILES - packup 20261205 (aggregate; details with abs path, size, sha256 and fetch command in each part)

Rule: files > 4 MB are referenced, not copied; logs > 1 MB are referenced unless noted. Crusoe NFS fetch (read-only):
`~/.claude/skills/machine-pool/scripts/spur_remote.sh 'tar -C <dir> -cf - <rel>' | tar -xf - -C <dest>`.

| part | not copied (summary) | detail file |
|---|---|---|
| 12 | run-dir files > 1.1 MB of the 8 arms (server/router logs, stages.txt, aiperf `server_metrics_export.json` ~620 MB/arm); flydsl 0.4.2 unpacked tree (277,320,898 B, aggregate sha256 23144062...660ce) and wheel (77,338,507 B, sha256 fa9adf07...816bf); flydsl 0.4.0 wheel; forge2 local overlay trees; Forge r3 `forge_results.tgz` (27,889,310 B, sha256 63e0d8ab...c57a); 4 duplicate gate topk build logs; port0523 dry-run outputs; the per-arm built topk `.so` (node-local, gone) | `parts/12_forge_overlay_e2e_0523/LARGE_FILES.md`, `results/refs/big_files_{sizes,sha256}.txt` |
| 13 | 97 run-dir files > 1 MB of 13 runs (8.97 GB; list with sizes and sha256 > 4 MB in `results/run_dirs_large_files.txt`); the 4 overlay dirs `overlay6_0523{,_notopk,_idx,_idxoff}` (4.3-282 MB, tree sha256 listed); 3 AKLR bundles (56-57 MB each, sha256 listed); local AKLR mirror/worktrees/venvs | `parts/13_aklr_closing/LARGE_FILES.md` |
| 14 | `forge_results.tgz` (same as part 12 row), NFS `forge_status_r3/live/` (47 MB), capture data `kfcap_v3121` (53 GB; routing.pt sha256 1c6a1330...4d47d), openai staging `/perf_apps/yihou/dsv41_decode_kf/round3_oai/` (size unknown, not reachable), scratch tar `/var/tmp/yihou/r3final_src_3548397.tar` | `parts/14_forge_r3_final/LARGE_FILES.md` |
| 15 | none (pool `ledger.json` / `outbox.jsonl` referenced; extract copied) | `parts/15_ops_incidents_20261205/LARGE_FILES.md` |

Top-level items not copied:
| abs path | size | why |
|---|---|---|
| `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204/` | ~101 MB full | previous kit; linked |
| `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204b/` | ~32 MB full | previous kit; linked |
| `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/research/q20261205/` | 3 notes, ~51 KB | written by the research subagents alongside this kit; linked from README |

## Large files that ARE in the kit (checked 2026-12-05 ~11:38Z with `find -size +1M`)
| file | bytes | note |
|---|---|---|
| `parts/12_forge_overlay_e2e_0523/integration/nfs_overlays/overlay6_0523_idxoff/flydsl042/` (175 files, one > 4 MB) | 266,167,798 total | **accidental duplicate** of the referenced NFS flydsl 0.4.2 tree (partial, `.so` excluded). Excluded from git (`GIT_SLIM_FILES.txt`). Deleting it needs the user's OK; not deleted |
| `parts/12_*/results/nfs_v3158/crsuse2-m2m-v3-158/gate_idx5/a_topk_build.log` | 2,884,492 | aiter top-k JIT build log (> 1 MB log kept by the part agent); not in git slim |
| `parts/13_*/results/nfs_results/results/crsuse2-m2m-v3-158/gate_idx{2,3,4,5}/a_topk_build.log` | 2,884,389-2,884,492 each | same kind; part 13 copied the whole NFS results dir; not in git slim |
| `parts/13_*/results/coverage/cov/aln3.d0.aklr.txt` | 1,064,002 | AKLR_TRACE lines of aln3 D (input of COVERAGE_ANALYSIS); not in git slim |
No other file in the kit is larger than 1 MB, and no file outside the accidental flydsl042 copy is larger than 4 MB.

## Duplicates inside the kit (identical by `diff -rq`, per the part READMEs)
- `parts/12_*/kernels/r3_final_pack/` == `parts/14_*/results/final_r3_20261204/` (~1.1 MB).
- `parts/12_*/e2e/kit_20261205-085319/` == `parts/13_*/scripts/kit_20261205-085319/` (554,718 B in the slim set each).
- `parts/12_*/results/nfs_v3158/` overlaps `parts/13_*/results/nfs_results/results/crsuse2-m2m-v3-158/`.
Kept as copied (both parts are self-contained); the lead may drop one at commit time.
