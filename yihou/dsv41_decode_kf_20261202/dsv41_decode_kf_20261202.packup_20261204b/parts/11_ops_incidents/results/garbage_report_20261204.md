# /home/yihou quota garbage report (READ-ONLY survey), 2026-12-04 ~10:30Z

Quota: psnfs01:/home/yihou 100G, used 98G, avail 3.0G (df at 09:44Z). Nothing was deleted, moved or written except this file.
Sizes = `du -x -h` on NFS (apparent block usage). /tmp and /var/tmp are the LOCAL disk (/dev/nvme4n1p2, 735G free) and do
NOT count against the /home quota.

## 1. Coarse breakdown of /home/yihou (du -x, depth 1-2)
| path | size |
|---|---|
| dev/git.16-19/infera.glm52.pd (almost all in yihou/) | 35G |
| dev/git.16-19/infera.dsv41 (almost all in yihou/) | 14G |
| .cache (uv 9.0G, pre-commit 874M, comgr 568M, huggingface 172M) | 11G |
| dev/git.16-19/infera.muse/yihou (muse_agentx_opt_20261027 5.9G, muse_vllm_20261118 1.8G) | 9.5G |
| dev/git.16-19/infera.aiopt.all | 5.1G |
| .claude (projects 3.8G: glm52-pd 1.2G, infera-dsv41 685M, muse 482M, sglang-pd-pp-dcp 443M, aiopt-all 442M) | 4.0G |
| miniconda3 | 2.3G |
| hf-cache (mtime 2026-06-12) | 1.6G |
| .local | 1.5G |
| dev/git.16-19/infera | 1.2G |
| .npm | 925M |
| dev/git.16-19 others (fast.script 914M, sglang.pd.pp.dcp 828M, aiter 806M, sglang 553M, claude-dashboard.pr118 448M, yihou.dsv41-e1b-sweep-20261202 436M, Mooncake 406M, ...) | ~6G |

**THIS task's workspace `infera.dsv41/yihou/dsv41_decode_kf_20261202` is only 3.1G of the 98G.** Cleaning all of it
cannot fix the quota; the large consumers are glm52.pd (35G), other dsv41 dirs (~11G), .cache (11G), muse (9.5G).

### Biggest yihou/ dirs (depth 1, du -x)
| path | size |
|---|---|
| infera.glm52.pd/yihou/glm52.patch-inventory_20261027 | 17G |
| infera.glm52.pd/yihou/mla_topk_20261110 | 15G |
| infera.dsv41/yihou/dsv41_vllm_pd_20261119 | 3.7G |
| infera.dsv41/yihou/dsv41_decode_kf_20261202 (THIS task) | 3.1G |
| infera.dsv41/yihou/dsv41_sglang_pd_20261127 | 2.9G |
| infera.glm52.pd/yihou/pr33059_20261102 | 2.8G |
| infera.dsv41/yihou/dsv41_pd_upstream_20261202 | 2.3G |
| infera.dsv41/yihou/dsv41_kf_20261120 | 1.4G |
These were not audited (out of scope); glm52 patch-inventory + mla_topk (32G together) are the obvious next survey.

## 2. This task (W = /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202)
Second-copy locations checked first-hand today:
- N = crusoe `/shared_nfs/yihou/dsv41_decode_kf/` (ls/du via spur_remote.sh): `refs/aiter_main` (HEAD 826369e9ab3f, 963M),
  `refs/aklr_clone` 103M, `refs/round2_refs` 136M, `refs/round3_refs` (5 briefs), `forge_kit_r3/src/{aklr 170M, hyperloom 72M}`,
  `calib_profiler` 93M, `results_t3` 36M, `packup_backup_20261204/...packup_20261204` 101M,
  round-2 `forge_status_consolidated/final_r2_20261203/forge_results.tgz` (7215 file entries).
- git: commit 626535bab (slim packup). Remote branches verified with `git branch -r --contains HEAD` per checkout.
- /var/tmp/yihou/dsv41_decode_kf_assets_backup_20261204 = 2.9G (local disk; a copy of N assets, KEEP).

### SAFE (second copy or regeneration path verified)
| # | path (under W) | size | what / created | evidence of second copy / regeneration |
|---|---|---|---|---|
| S1 | measure/calibprof/repo | 613M | rocprof-sdk fork clone + submodules, 12-02 15:00 (calibprof build) | HEAD ae7c95f4aa is on origin/diag/rocm72-capture-node-map-v35 (github jiejingzhangamd/rocm-systems); source tarball also in W stage + N calib_profiler; packup LARGE_FILES "re-clonable" |
| S2 | forge/ab_overlay5/ref/aiter_main_826369e9a | ~282M (ref/ total 505M) | aiter main tree for overlay5 topk build, 12-04 01:56 | N refs/aiter_main HEAD = 826369e9ab3fd2a52a88239122901512c6e6262d (verified); ab_overlay6/build_topk_main.sh asks for "an NFS copy" as MAIN_SRC |
| S3 | forge/ab_overlay5/ref/aiter_img_581579ab | ~242M | aiter at image commit, 12-04 01:53 | 581579ab is on aiter origin/main (verified in prep/aiter_src, clean status); same commit as prep/aiter_src |
| S4 | forge/kit/local_test/nfs_mirror | 243M | `launch_all.sh 0 --dry-run` staging mirror (kit/skill/src), 12-03 03:52 | regenerable by the same dry-run; src = forge/src copy, staged real copy on N forge_kit_r3 |
| S5 | forge/kit/local_test/preflight | 206M | KB option B fallback sources (AKLR 5d59c935, Hyperloom fa94e001), 12-02 22:14 | option B unused: kit_r3 kit.env default KB_OPTION=A, N forge_kit_r3 has only src/ (no src_fallback); public repos; kit_r3 looks under its OWN local_test, not kit/ |
| S6 | forge/kit/local_test/{capture_test_* x13, node_test_* x7, mtest_yihou, launch_all_*.log x49, setup_*.log} | ~18M | CPU test outputs of the round-1/2 kit, 12-02..03 | regenerable by kit tests; packup LARGE_FILES lists as CPU test outputs |
| S7 | research/round2_refs | 136M | round-2 briefs + sparse aiter/MoE checkouts, 12-03 12:22 | N refs/round2_refs 136M (same du); src_* are public aiter commits 826369e9a / 333b78da1 |
| S8 | research/aklr_clone | 103M | AKLR clone 7ce3f94, 12-02 08:04 | on origin/main (verified); N refs/aklr_clone 103M |
| S9 | aklr_e2e/src_5d5 | 96M | sglang 5d521f0d2a export for source reading, 12-02 08:18 | commit present in yihou/dsv41_sglang_pd_20261127/research/nightly_why/sglang_git and on origin (sgl-project/sglang); PLAN.md line 11 says exported from there |
| S10 | aklr_e2e/aklr_src | 146M (incl. build/ 63M) | AKLR 7ce3f94 copy + aklr_admit_targets.patch + wheel build dir, 12-02 08:26 | `diff -rq` vs research/aklr_clone = only hook.py (the patch) + build/ + egg-info; patch kept at aklr_e2e/aklr_admit_targets.patch; wheel kept at aklr_e2e/wheel. (AKLR returns for the final KPI; rebuild = clone + patch) |
| S11 | measure/calibprof/stage | 93M | rocprof-sdk-src.tar.gz 68M + cmake/ninja wheels, 12-02 15:04 | N calib_profiler 93M; LARGE_FILES lists W+N with sha256; wheels on PyPI |
| S12 | all `__pycache__` under W | 3.6M | python bytecode | regenerated on import |
| | **SAFE total** | **~2.18G** | | |

### KEEP now (needed by running round-3 Forge / KB handoff); become SAFE after round 3 ends
| path | size | why kept | later regeneration path |
|---|---|---|---|
| forge/src/{aklr,hyperloom} | 242M | kit_r3/launch_all.sh line 56 rsyncs `$FORGE/src/aklr`, `$FORGE/src/hyperloom` at stage | N forge_kit_r3/src (170M+72M); AKLR 3e4ed985 on origin/main, Hyperloom 7d51b4af on origin/AKLR |
| prep/aiter_src | 263M | kit_r3/build/make_ws.py line 30 AITER_FULL | aiter 581579ab public, clean |
| research/sgl5d5 | 69M | make_ws.py line 31 SGL_FULL; ab_overlay6 source notes | sglang 5d521f0d2a public + nightly_why/sglang_git |
| forge/img_src | 76M | make_ws.py img_src | extracted from the image digest |
| research/round3_refs (incl. r2_forge_results 117M) | 117M | round-3 FORGE_BRIEFs (12-04 09:06) point into r2_forge_results | r2_forge_results = extraction of N round-2 forge_results.tgz (7215 files local = 7215 tgz entries) |
| forge/kit_r3 (8.1M), forge/ab_overlay6 (3.5M), kb_handoffs_20261204 (22M incl. store 12M) | 34M | named in the brief as live | - |
| ~/.claude/projects/-home-yihou-dev-git-16-19-infera-dsv41/7849b4d4-* | 511M dir + 166M jsonl | live leader session (jsonl mtime 12-04 09:49) | - |

### ASK
| path | size | why ask |
|---|---|---|
| W/dsv41_decode_kf_20261202.packup_20261204 | 101M | has a full copy on N packup_backup (du 101M) + slim in git 626535bab, but it is the deliverable; ASSETS.md says PK is the record of single-copy docs (S1-S6 there) |
| measure/results/t3 | 37M | ASSETS says W + N results_t3 + PK; N du 36M vs W 37M, not hashed by me |
| forge/ab_overlay5 scratch (_recon_*, _it, _ov_indexer_recon, raw_main, root_r2/_work) | ~5M | tiny; ab_overlay6/test_ov_mhc.py expects `HERE/_recon_mhc`, which ab_overlay6 lacks (ab_overlay5/_recon_mhc may be its only source). Not worth deleting |
| aklr_e2e/aklr_src (if AKLR submission work restarts soon) | 146M | SAFE by evidence, but the user said AKLR is the final KPI; keeping avoids a re-clone |

### Not this task / not quota
- /tmp/yihou_* created 12-02..04: 2.8M total; /var/tmp/yihou: 37G total — LOCAL disk, no effect on the /home quota.
- yihou.dsv41-e1b-sweep-20261202 (436M, InferenceX/SGLang checkouts, 12-02..04) — another dsv41 sweep, not the decode-KF task; owner session unknown -> ASK.
- ~/.cache/uv 9.0G: only 26 of 383 archive entries (109M) are newer than 12-02; files are hard-linked into venvs (nlink 2-8 seen), so `uv cache clean` frees less than 9G and may matter for venvs -> ASK.
- ~/.cache/pre-commit 874M (mtime 12-02), comgr 568M (11-18), hf-cache 1.6G (06-12), .npm 925M (11-11) -> ASK (regenerable caches, not this task).
