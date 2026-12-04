# LARGE_FILES (merged; not copied into this packup, user decides)

The packup rule was: files > 4 MB and logs > 1 MB are listed here, not copied. Each part's LARGE_FILES.md has the full
per-file sha256. This merged list keeps one row per file or directory, except two groups that are collapsed:
- the 63 kfcap indexer chains (part 3, sec. A2 has one row per file);
- the 27 e2e run files of 12-04 (part 6 lists them one by one).

- Hashes were computed 2026-12-04, on the crusoe login node (read-only) or locally.
- NFS files > 2 GB have size + mtime only.
- Directories have size and file count. Part 5 also gives a directory hash.

## Size totals (as listed by the parts; approximate where a part gave MB or du)
| group | count | size |
|---|---|---|
| Part 1 local (tarball, wheels, d0 batch lines, fork clone dir, gemm_tune dir) | 6 | 0.75 GB |
| Part 1 crusoe NFS (4 calib traces, NFS copies of tarball/wheel, v200mp + v200c2 logs/exports) | 22 | 1.39 GB |
| Part 3 crusoe NFS (kfcap_v3121 dir, round-1 pack dir, live state, overlay caches, forge_kit, forge staging) | 6 | 57.21 GB |
| Part 3 local (KB option B git packs + mirror duplicates, forge/src, img_src, test outputs) | 7 | 0.58 GB |
| Part 4 crusoe NFS (round-2 forge_results.tgz, 5 live state dirs, refs aiter_main / aklr_clone / DeepSelect / round2_refs) | 10 | 1.33 GB |
| Part 4 local (aiter / MoE reference checkouts) | 5 | 0.14 GB |
| Part 5 local (ref/ aiter trees, recon/scratch dirs) + 1 NFS log | 11 | 0.53 GB |
| Part 6 crusoe NFS (k5x182 / k5a182 / k5q182 logs, stages, aiperf exports) | 27 | 2.73 GB |
| Part 6 local (AKLR wheel, 2 AKLR traces) | 3 | 0.02 GB |
| **Total** | **97 rows** | **about 64.7 GB**, of which kfcap_v3121 is 56.45 GB; **about 8.2 GB without kfcap** |

The counts above are not double-counted, with two exceptions:
- part 1 lists the calibprof tarball and cmake wheel twice (local + NFS);
- part 3 lists the KB option B packs twice (source + mirror).

kfcap_v3121 is listed in both parts 3 and 4 but is counted once. Not counted at all:
- the model weights, about 476 GB of shared storage;
- the openai `/perf_apps` AKLR run dirs (not reachable at pack time; sizes unknown).

## Single-copy items (the ones a decision is most needed for)
| path | size | sha256 / id | part | why |
|---|---|---|---|---|
| N `/shared_nfs/yihou/dsv41_decode_kf/kfcap_v3121/` (idx/ 63 files + routing + logs) | 56,452,183,921 B, 71 files (mtime 2026-12-03 07:07:55Z) | per file in part 3 sec. A2 (52 sha256, 11 files > 2 GB size+mtime) | 3, 4 | only real-text indexer inputs and MoE routing; recapture = node + ~1.5 h |
| N `.../kfcap_v3121/logs/kfcap.log` | 1,161,405 B | 2c0e4d51145a6b06f8f82ee21a0771e580a922844a226e456c9a7a2e193daf9c | 3 | capture log |
| N `.../forge_status_campaigns/final_20261203/forge_results.tgz` | 36,958,124 B | 57d786bd0865eedc0fda263386aead60169c4374985e401b6d4208282aed1c57 | 3 | round-1 Forge results; node originals deleted |
| N `.../forge_status_campaigns/live/<op>/state/` | 39,801,700 B (dir) | not hashed | 3 | round-1 live KEEP state |
| N `.../forge_status_consolidated/final_r2_20261203/forge_results.tgz` | 27,380,019 B | f47a198036891f43a543f497153c1acdc4ea1491470f2325832ff5c3a1056926 | 4 | round-2 per-iteration logs + sealed worksets |
| N `.../forge_status_consolidated/live/<op>/state/` (5 dirs) | 4,411,136 + 6,846,190 + 12,766,734 + 13,205,652 + 4,955,287 B | dirs | 4 | round-2 live state |
| N `.../node_v3200_final/calib_traces/trace-31326..31329.json` | 75,763,936 / 76,277,996 / 76,359,612 / 76,322,347 B | f9748033... / 2dbc315f... / 113b0449... / 909124ba... (full hashes in part 1) | 1 | calibrated D traces (raw evidence for HOT_OPS) |
| N `.../node/n182_topk_build2.out` | 2,827,695 B | 8e113fc1c25fd69116b0e4edd6cd990178e2c0d5024f33ba9605236415b4237e | 5 | successful topk build log |
| NR `runs/s16-v200mp-*` D/P0/P1 server.log, router.log, stages.txt, aiperf exports (9 files) | 3.6 MB to 647 MB each, about 925 MB in total | part 1 table | 1 | baseline repro run; D log = parity reference 34.6 ms |
| NR `runs/s16-v200c2-*` logs, stages, client records (7 files) | about 67 MB in total | part 1 table | 1 | calibrated-profile e2e run |
| NR `runs/s16-k5a182-*` (9 files: d0/p0/p1 server.log, router.log, stages.txt, 4 aiperf exports) | about 896 MB in total; d0/server.log 3,578,375 B sha256 50206570... | part 6 table | 6 | arm A e2e; D log = step-bin source |
| NR `runs/s16-k5x182-*` (9 files) | about 922 MB; d0/server.log 3,580,069 B sha256 c52c6e71... | part 6 table | 6 | X1 (overlay inactive) |
| NR `runs/s16-k5q182-*` (9 files) | about 907 MB; d0/server.log 3,749,983 B sha256 38b498b1... | part 6 table | 6 | X2 (overlay5q active), the main result |
| W `aklr_e2e/results/n633ak/aklr_trace_p0.txt`, `aklr_trace_p1.txt` | 4,338,597 / 4,179,831 B | a4bb7fe1... / 464ad7ae... | 6 | AKLR route traces (12-02) |

## Items with a second copy, or re-creatable
| path | size | id | part | note |
|---|---|---|---|---|
| W `measure/results/e2e_v200mp/d0_decode_batch_lines.log` | 1,452,358 B | 0c1c5105bb014b2ad46e3ea01aedca5e77818726cba91d37ad5abf7c78db7c5d | 1 | extracted from the NR D log |
| W + N `calibprof/stage/rocprof-sdk-src.tar.gz` | 68,698,391 B | cf0f8e17ae99a8c841acf6166c91bc3989092e2e1605e49c7b78c99e793baf61 | 1 | fork ae7c95f4 + 13 submodules |
| W + N `calibprof/stage/wheels/cmake-3.31.10-*.whl`; W `ninja-1.13.2-*.whl` | 27,808,794 B; 183,365 B | 2f766bb4...; 65a24341... | 1 | public PyPI |
| W `measure/calibprof/repo/` | ~613 MB | git ae7c95f4aa81330c1c5e05a5ee3ebc7977d8496b | 1 | re-clonable |
| W `measure/gemm_tune/` | 7.4 MB dir | - | 1/2 | content copied into part 2 |
| N `t3_abc_20261203/ab_overlay2_kit/{cache,home}` | ~9.6 MB | - | 3 | JIT caches, regenerable |
| N `forge_kit/` | 242 MB | - | 3 | staged kit (15:07Z version) + Hyperloom/AKLR checkouts |
| N `forge/{img_src,src,stage}` | 158 + 241 + 0.37 MB | - | 3 | superseded first-forge staging |
| N `forge_status_campaigns/final_20261203/` | 37,717,640 B, 77 files | - | 3, 4 | round-1 pack (patches/bundles also in part 3) |
| W `forge/kit/local_test/preflight/sources/*/.git/objects/pack/*.pack` (3) + nfs_mirror duplicates | 89,389,077 + 12,158,428 + 21,277,359 B (x2) | 6f222125... / 27ebd52c... / 3bfa5416... | 3 | KB option B (unused); public repos |
| W `forge/src/{aklr,hyperloom}` | 242 MB | AKLR 3e4ed98, Hyperloom 7d51b4af | 3 | KB option A sources; public |
| W `forge/img_src/{aiter,sglang}` | 76 MB | - | 3 | from the image digest |
| W `forge/kit/local_test/{capture_test_*,node_test_*,mtest_yihou}` | ~1.2-1.3 MB each | - | 3 | CPU test outputs |
| N `refs/aiter_main/` | 1,004,753,888 B, 16,989 files | git 826369e9ab3fd2a52a88239122901512c6e6262d | 4 | re-clonable |
| N `refs/aklr_clone/` | 107,347,929 B | git 7ce3f9485b79de56f2b4a8a82c3aad0797a88839 | 4 | re-clonable |
| N `refs/DeepSelect/` | 1,206,027 B | git e90f113014a2b8ad49082ecc4829c4511b1e9c13 | 4 | re-clonable |
| N `refs/round2_refs/` | 141,641,405 B | briefs equal to local | 4 | briefs copied into part 4 |
| W `research/round2_refs/src_{gemm,mhc,smla}/aiter` | 34.9 / 32.3 / 34.2 MB | git 826369e9ab3f... | 4 | sparse checkouts |
| W `research/round2_refs/src_moe_aiter`, `src_moe_amdk` | 35,014,386 B; 3,374,603 B | git 333b78da...; 5f73434f... | 4 | MoE references |
| W `forge/ab_overlay5/ref/aiter_main_826369e9a` | 282,451,542 B, 9316 files | dir 6e3610dc...19872349 | 5 | second copy N `refs/aiter_main` |
| W `forge/ab_overlay5/ref/aiter_img_581579ab` | 242,124,606 B | dir 58d5d7a6...8f964bb0 | 5 | from the image / git |
| W `forge/ab_overlay5/{ref/raw_main,_recon_moe,_recon_smla,_recon_mhc,_ov_indexer_recon,src,root_r2/_work,_it}` | 0.07-1.8 MB each, about 7.3 MB in total | dir hashes in part 5 | 5 | shim-author scratch; per RUNPLAN identical to root_r2/src |
| W `aklr_e2e/wheel/aklr-0.1.dev0+g7ce3f94.yihou-py3-none-any.whl` | 15,376,918 B | 3e83355a9ca40fad846c92f40a30af7d28eee00aecc64eecc8398848f9948fd1 | 6 | rebuildable from `aklr_e2e/aklr_src`; openai copy not re-checked |
| `/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash` | ~476 GB | not hashed | all | shared model weights (not ours) |

Also on NR, not hashed (failed or stopped runs, context only):
- `runs/s16-v200cp-*` (60 MB + 46 MB)
- `runs/s16-v200m2-*` (5.3 MB + 1.3 MB)
- openai `/perf_apps/yihou/dsv41_vllm_pd_20261119/runs/s16-n633a{k,b}-*` (not reachable at pack time)
