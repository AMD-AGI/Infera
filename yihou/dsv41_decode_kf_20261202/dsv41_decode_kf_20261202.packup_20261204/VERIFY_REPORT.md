# VERIFY_REPORT: cold-read completeness check of this packup (2026-12-04)

Reviewer stance: read only this packup (plus existence checks of the absolute paths it names). Walked
`~/.claude/skills/experiment-result-packup/references/checklist.md` item by item for the whole kit and each of the 6 parts.
Nothing in the packup was edited; this file is the only file written. No GPU node, docker or NFS write was involved.

Legend: PASS = present and concrete. PARTIAL = present, with a fixable hole (fix listed). FAIL = missing (fix listed).
GAP-REC = cannot be captured any more, and the gap is recorded explicitly in the kit (acceptable per the checklist).
N/A = does not apply, with the reason.

## 0. Verdict
- **Overall: usable as a reproduction kit, with 14 fixes below (none blocks reading the results; 5 affect a cold reproducer:
  F1, F2, F4, F5, F6).**
- Mechanical checks run for this report:
  - Size rule: `find -size +4M` = 0 files; no file > 1 MiB at all (so no log > 1 MB was copied). PASS.
  - Secrets: regex scan for `sk-ant-`, `ak-<16+>`, `ghp_`, `github_pat_`, `hf_<20+>`, `AKIA`, `xox[bp]-`, PEM private keys, JWT,
    `Bearer <token>`, and `API_KEY|TOKEN|PASSWORD|SECRET|CUSTOM_HEADERS = <16+ chars>` over all 3,596 files: only hits are the
    regex sources in `parts/1_measure/scripts/common/redact.py` and the env var name `SGLANG_SIMULATE_ACC_TOKEN_MODE`.
    The 6 copied `*.env` files (`dsv41_nt_d.env` x4, `kit.env` x2) contain no credential values (kit.env only names
    `ENVF=$HOME/.yihou_forge.env`). PASS.
  - Script existence: every `scripts/...` name in each part's REPRODUCE.md was resolved against that part's `scripts/`.
    All resolve except the external ones listed in F1-F3, F5.
  - Headline numbers re-read from the copied result files: round-1 FINAL.log, round-2 `final_remeasure_r2.csv` /
    `ab_table_abr2.md`, r5 `ab_table_r5.md`, e2e `e2e_step_bins_v3182.md` all equal the README tables. PASS.
  - Hashes spot-checked: X2 `sitecustomize.py` md5 0888e31f... equals the workspace original; KIT_VERSION files of parts 3/4
    say 02a3ff5f8 / 2026-12-03T15:07:14Z; repo HEAD `02a3ff5f880bb4be0e228e682e2f9b6a4557637a` matches `git rev-parse HEAD`.
    `parts/3_forge_r1/spec/mission.md.copy_20261204` is byte-identical to the live `mission.md` (185 lines).

## 1. Whole-kit checklist
| # | item | status | evidence / fix |
|---|---|---|---|
| 1.1 | Experiment date absolute | PASS | README "Ran: 2026-12-02 ~08:20Z to 2026-12-04 ~07:15Z" |
| 1.2 | Per-run timestamps | PASS | run dirs keep tags; timeline table; per-part When sections |
| 1.3 | Multi-day range + what changed | PASS | README timeline + "Targets, as they evolved" |
| 2.1 | Goal in 2-3 sentences | PASS | README Task section |
| 2.2 | Spec copied or linked by exact path | PARTIAL | copy exists (`parts/3_forge_r1/spec/mission.md.copy_20261204`, `PLAN.md.copy`) but README/environment/notes point to `../mission.md`, `../coordination/team-polls.md` (relative into scratch). Fix F7 |
| 2.3 | Success criteria verbatim | PARTIAL | criteria are paraphrased. Fix F8 |
| 2.4 | Result against each criterion | PASS | per-op table vs 2x and 1.5x; step table vs -30% and 10% gate |
| 3.1 | Hostnames + roles | PASS | environment.md node table |
| 3.2 | GPU model + count | PASS | 8x MI355X gfx950 |
| 3.3 | CPU model, RAM | GAP-REC | environment.md GAP line |
| 3.4 | Driver / ROCm | PARTIAL | ROCm 10.0.0 TheRock + HIP 7.15.26333 recorded; amdgpu/firmware GAP-REC |
| 3.5 | RDMA fabric | PARTIAL | NIC/firmware GAP-REC; but the known fact "Mooncake over ionic_2, single-node 2P1D" (part 1 README) is missing from environment.md. Fix F9 |
| 4.1 | Image tag | PASS | |
| 4.2 | Image digest | PASS | sha256:324984b5...971d everywhere |
| 4.3 | Dockerfile | FAIL (wording) | no statement. Fix F10 (state N/A: public prebuilt image, no Dockerfile) |
| 4.4 | Repo branch + SHA | PASS | dev/yihou/dsv41 @ 02a3ff5f8...; workspace untracked is stated |
| 4.5 | Key library versions | PARTIAL | sglang/aiter/torch/triton/flydsl/Hyperloom/AKLR/fork commits PASS; the **benchmark client image** `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111` (every e2e `client_docker_cmd.txt`) and client venv are not in environment.md. Fix F4 |
| 5.1 | Scripts copied verbatim | PASS | per-part `scripts/` |
| 5.2 | REPRODUCE ordered + copy-pasteable | PASS | top-level + per part |
| 5.3 | Every referenced script exists | PARTIAL | see F1, F2, F3, F5 |
| 5.4 | Result-affecting env vars | PASS | SGLANG_SIMULATE_ACC_LEN, KFOV_*, FLYDSL_RUNTIME_CACHE_DIR, AITER_JIT_DIR (notes T3/T7/T13) |
| 5.5 | Non-obvious flags explained | PASS | MR 1024 (T6), accept len (T7), `--synthetic-prefix-tail`, NODE_ROLE |
| 6.1 | Patches as .patch/.diff | PASS | parts 1, 3, 4, 6; part 2 `.patch` + `.py.txt`; part 5 N/A with reason (full checkout files) |
| 6.2 | Patch notes what/why/how/context | PASS | PATCHES.md / NOTES.md in each patches/ |
| 6.3 | Inline fixes called out | PASS | T13 topk workarounds live in topk2/topk3 scripts, said so |
| 7.1 | Model weights path | PASS | `/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash` |
| 7.2 | Datasets / inputs | PARTIAL | AgentX dataset + HF cache only in part 3 REPRODUCE (rev 23f152f6); kfcap NFS path PASS; missing at top level, plus tokenizer snapshot. Fix F4 |
| 7.3 | Uncommitted local files | PASS | ASSETS.md "W untracked"; single-copy table |
| 7.4 | Host-injected libs | PARTIAL | GEM allocator `ws/gem_main_r10` named, but its source location (12-01 packup `patches/hip_gem_alloc`) is not given; calibprof `.so` mount PASS (T14). Fix F5 |
| 8.1 | Registry login | PASS | anonymous public pull |
| 8.2 | Cluster / SSH | PASS | secrets.md |
| 8.3 | API keys named not pasted | PASS | Forge gateway env var names + 0600 file locations |
| 8.4 | No secret value leaked | PASS | scan above |
| 9.1 | notes.md what/why/how/context | PASS | T1-T17 + per part |
| 9.2 | Known failure modes | PASS | T1, T2, T4, T6, T8, T10, T13 |
| 10.1 | Machine-readable numbers | PASS | csv/json in every part |
| 10.2 | Plots / summary tables | PASS | md tables (no plots existed) |
| 10.3 | Results tie to criteria | PARTIAL | tie is correct; top README calls the e2e "D step median" without saying it is a log-derived estimate (running x accept / gen_tput), which part 6 notes N3 says. Fix F11 |
| 11.1 | No original deleted; copies only | PASS (as far as the kit can show) | notes T17 lists leftovers, nothing deleted |
| 11.2 | Files > 4 MB: user asked | PASS | none copied; LARGE_FILES.md for user decision |
| 11.3 | Logs: user asked | PASS | logs > 1 MB listed only |
| 11.4 | Cold-read, no dangling pointers | PARTIAL | F6, F7, F12 |

## 2. Per-part matrix
Columns follow the checklist sections. All six parts have README, REPRODUCE, scripts/, results/, notes, LARGE_FILES, ASSETS.

| part | 1 time | 2 spec/bar | 3 hw | 4 sw | 5 scripts | 6 patches | 7 deps | 8 secrets | 9 notes | 10 results | 11 hygiene |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1_measure | PASS | PASS | GAP-REC | PASS | PARTIAL (F2) | PASS | PASS | PASS | PASS | PASS | PASS |
| 2_gemm_tune | PASS | PARTIAL (F7) | GAP-REC | PASS | PARTIAL (F3) | PASS | PARTIAL (F13) | PASS | PASS | PASS (3 table generators not saved, recorded GAP) | PASS |
| 3_forge_r1 | PASS | PASS (spec/ copied) | GAP-REC | PASS | PARTIAL (F12; kit bytes = 15:07Z version, recorded N1) | PASS | PARTIAL (F13) | PASS | PASS | PASS | PARTIAL (F14: empty dirs) |
| 4_forge_r2 | PASS | PASS | GAP-REC | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| 5_overlay5_ab | PASS | PASS | GAP-REC | PASS | PARTIAL (F6) | N/A (stated) | PASS | PASS | PASS | PASS | PASS |
| 6_e2e_c320 | PASS | PASS | GAP-REC | PARTIAL (F4) | PARTIAL (F1, F6) | PASS | PARTIAL (F5) | PASS | PASS | PASS | PASS |

## 3. Exact fixes needed
Priority A = a cold reproducer gets stuck. Priority B = correctness of pointers / wording. Priority C = cosmetic.

**F1 (A, part 6 REPRODUCE B0).** `$N/ws/scripts/kit/{run_point.sh,cru_env.sh}` are required by the chain but not in
`parts/6_e2e_c320/scripts/`. Copy (both are small) from
`/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_sglang_pd_20261127/dsv41_sglang_pd_20261127.packup_20261201/scripts/kit/{run_point.sh,cru_env.sh}`
into `parts/6_e2e_c320/scripts/nightly_base/` after confirming they are byte-identical to the NFS copies
(`spur_remote.sh 'sha256sum /shared_nfs/yihou/dsv41_vllm_pd_20261119/ws/scripts/kit/{run_point.sh,cru_env.sh}'`), and name them in B0.

**F2 (A, part 1 REPRODUCE sec. 0 and 1a).** (a) `stage_model.sh` is referenced only at
`/shared_nfs/yihou/dsv41_vllm_pd_20261119/llying_repro/w/scripts/stage_model.sh`; copy it to `parts/1_measure/scripts/nfs_chain/`.
(b) Step 1a runs `.../yihou/dsv41_decode_kf_20261202/measure/scripts/sync_kit_nt.sh` (scratch workspace). The packed copy
works as-is because `$P/scripts/` already has the `tool3_nt/ tool2_nt/ common/ presets/` layout the script resolves from its
parent dir: replace the line with `bash $P/scripts/measure_scripts/sync_kit_nt.sh <node> /mnt/m2m_nobackup/yihou/dsv41_decode_kf/kit`
and add that the script uses ssh+rsync (on crusoe, stage via NFS + `spur exec`, as the 12-02 run did).

**F3 (B, part 2 REPRODUCE sec. 0).** The kit source is given as `yihou/dsv41_decode_kf_20261202/measure/{...}` (repo-relative).
Replace with `$PK/../1_measure/scripts/{common,tool3_nt,tool2_nt,presets}` and `bash $PK/../1_measure/scripts/measure_scripts/sync_kit_nt.sh`.
`create_container.sh` is at `parts/1_measure/scripts/tool3_nt/scripts/create_container.sh`; say so (also in parts 4 A3 and 5 step 2,
which reference it only as `$KIT_DIR/sglang_inproc/tool3_spec_step/scripts/create_container.sh`).

**F4 (A, environment.md + top REPRODUCE sec. 0).** Add the client-side and dataset dependencies that every e2e used
(read from `parts/*/results/**/client_docker_cmd.txt`):
- client container image `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111` (digest not recorded: say GAP);
- `/shared_nfs/yihou/dsv41_vllm_pd_20261119/venv-agentx` (client venv, `python -m infx.bench agentic`);
- `/shared_nfs/yihou/dsv41_vllm_pd_20261119/stage/inferencex-e2e` (PYTHONPATH of the client);
- `/shared_nfs/yihou/dsv41_vllm_pd_20261119/hf_home` (HF offline cache: dataset `semianalysisai/cc-traces-weka-062126`
  revision 23f152f6 per part 3 REPRODUCE, `WEKA_LOADER_OVERRIDE=semianalysis_cc_traces_weka_062126`; tokenizer snapshot
  `models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/314113f8a7dadb388215396ba5fbee2c610a04d6`).
State whether each has a second copy (ASSETS.md); none of them is listed there now.

**F5 (A, part 6 B0 + environment.md).** GEM allocator `$N/ws/gem_main_r10` (`libhip_gem_alloc.so` + mooncake overlay) is
NFS-only in this kit. Point to its source:
`/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_sglang_pd_20261127/dsv41_sglang_pd_20261127.packup_20261201/patches/hip_gem_alloc`
and add an ASSETS.md row (second copy = that source, binary itself NFS-only).

**F6 (A, parts 5 and 6: bare scratch-relative pointers).**
- Part 5 REPRODUCE step 3: `<forge/kit/stage>` and `forge/final_r2_20261203` -> `$PK/parts/4_forge_r2/scripts/kit_core/stage` and
  `$PK/parts/4_forge_r2/patches/patches` (or absolute W paths).
- Part 6 REPRODUCE B1.2: `local forge/ab_overlay5` -> `$PK/parts/5_overlay5_ab/scripts/overlay5/`.
- Part 6 REPRODUCE B1.3: `ab_overlay5/build_topk_main.sh` and `forge/ab_overlay5/BUILD_NOTE_topk.md` ->
  `$PK/parts/5_overlay5_ab/scripts/overlay5/build_topk_main.sh`, `$PK/parts/5_overlay5_ab/source_docs/BUILD_NOTE_topk.md`, and say
  "use `scripts/node_n182/yihou_n182_topk2.sh` + `topk3.sh` (notes T13), the bare script fails".
- Part 6 REPRODUCE sec. A: `local yihou/dsv41_decode_kf_20261202/aklr_e2e/wheel/` and `aklr_e2e/aklr_src` -> absolute
  `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/aklr_e2e/{wheel,aklr_src}`.
- Part 6 B3: `bash verify_kfov5.sh` -> `bash PART/scripts/e2e_kfov5/verify_kfov5.sh` (or its NFS path).
- Part 6 B4: add "local copy: `results/ledger_k5_v3182.csv`" next to `$N/results/ledger.csv`.
- Part 6 ASSETS row "built top-k .so": `forge/ab_overlay5/BUILD_NOTE_topk.md` -> part 5 `source_docs/`.

**F7 (B, spec pointers).** Replace `../mission.md` (README.md line 9, environment.md line 3, notes.md line 3),
`../../../mission.md` (parts/2_gemm_tune/README.md line 7) with `parts/3_forge_r1/spec/mission.md.copy_20261204` (relative to the
kit root) plus the absolute original path. `../coordination/team-polls.md` has no copy in the kit: either copy it
(`coordination/team-polls.md` of W; check size) into e.g. `parts/3_forge_r1/spec/`, or write its absolute path and add it to
ASSETS S6 (it is already listed there as single-copy). Same for `../forge/kit/local_test/preflight/sources` and
`../research/round2_refs/src_moe_*` in environment.md lines 57, 61: use absolute W paths.

**F8 (B, README "Task" section).** Quote the bars verbatim from the mission copy, e.g. line 14
("TARGET (user 2026-12-03): decode step -30%+ ...") and line 45 ("Target 2x per op inside the shape range."), and the
10% gate line (mission ~12-04 01:40Z entry), each with its line number in `mission.md.copy_20261204`.

**F9 (B, environment.md Deployment).** Add "KV transfer: Mooncake over `ionic_2`, P and D on the same node (part 1 README,
`cmd.txt`/`s3.log`)". Keep the NIC driver/firmware GAP line.

**F10 (C, environment.md Software).** Add a row "Dockerfile: N/A, public prebuilt image pinned by digest; no image was built."

**F11 (B, README results table + part 6 headline).** Label the e2e row "D step median (estimated from D `Decode batch` log
lines: running x accept / gen_tput; not a kernel timer, part 6 notes N3)" and repeat part 6's caveat that the running-request
mix differs between arms (X2 mean 23.8 vs A 25.4 per rank).

**F12 (B, part 3 REPRODUCE sec. 1).** "make_ws.py expects ../../prep/aiter_src relative to kit/build": after
`cp -a $PART/scripts/kit <dir>/forge/kit` this breaks. Add the exact staging step: aiter 581579ab checkout at
`<dir>/prep/aiter_src` (source: `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/prep/aiter_src`, 263 MB,
or `parts/2_gemm_tune/scripts/prep/fetch_aiter.sh`) and `forge/img_src/{aiter,sglang}` (absolute W path, or how to extract
from the image).

**F13 (C, LARGE_FILES).** `W/prep/aiter_src` (263 MB, aiter 581579ab checkout; read by make_ws.py and by part 2 step 1) is
not listed in any LARGE_FILES.md; add it to part 2 or 3 (re-clonable, commit 581579ab51ca26ddd4a08a6aa6aa983a78aaf276).
Part 3 round-1 live state dirs (39.8 MB, NFS single copy, S10) are "not hashed": add a dir hash (same method as part 5:
sha256 of the sorted `sha256sum` list) so a later copy can be verified.

**F14 (C, part 3 hygiene).** Two empty dirs: `parts/3_forge_r1/notes_src/` (already noted in T17) and
`parts/3_forge_r1/results/nfs_status/forge_status_capture/remeasure/` (an empty dir on NFS copied as is). Add one line in
part 3 notes that the second is empty at source, or leave as is; nothing to delete without the user's word.

Also minor wording (no fix strictly needed): part 4 README says "overlay5 and the c320 e2e are part 5" (the e2e is part 6);
part 5 README says the e2e "is a different part" (name part 6).

## 4. Single-copy assets (as declared by the kit, confirmed consistent across ASSETS files)
- Local disk only (W + PK on the same disk): X2 activation fix `ab_overlay5q/sitecustomize.py` (S1), overlay5 reviews/HITS (S2),
  measure docs (S3), GEMM tables (S4), `dbg_d4_kfov5q.sh` (S5), mission/PLAN/team-polls/research/prep (S6), AKLR traces (S14).
  The kit itself is on the same disk as W; ASSETS.md recommends streaming PK to NFS or committing it (not done).
- NFS only: kfcap_v3121 (56.45 GB, S7), round-1/round-2 `forge_results.tgz` (S8, S9), live state dirs (S10), calibrated traces
  (S11), e2e D/P server.log + aiperf exports (S12; the D logs are the only source of the e2e step-bin numbers), topk build log
  (S13), GEM allocator binary (F5).
- Lost: built topk `.so` (rebuild documented), node-local X2 kit, GEMM `tri_runs/`, calibprof BUILD dir, round-1 exact kit bytes,
  round-2 tool3 runtime.log (L1-L6).
- Not added by this report: client venv / inferencex-e2e stage / hf_home (F4) have unknown copy status.

## 5. Scratch left outside the kit
Present on this host (verified with ls), created by pack-up agents, not deleted: `/tmp/yihou_m1_{list.txt,local.md5,nfs.md5,cp_local.md5,cp_nfs.md5}`,
`/tmp/yihou_p3_idx_list.txt`, `/tmp/yihou_p4_nfs.sha`, `/tmp/yihou_ov5_test_ov_{gemm,indexer,mhc,moe,smla,topk}.log`,
`/tmp/yihou_gd.diff`, `/var/tmp/yihou/p456_assets.txt`, `/var/tmp/yihou/m1patchtest.JvZc/`. Matches notes T17.

## 6. Fixes applied (2026-12-04, after this report)
F1-F14 applied in place (copies only; nothing outside the kit changed). New files: `spec/{mission.md,PLAN.md,team-polls.md,watchdog.md}`;
`parts/6_e2e_c320/scripts/nightly_base/{run_point.sh,cru_env.sh,client_selftest.sh,gem_main_r10_src/}`;
`parts/6_e2e_c320/results/client_env/freeze.txt`; `parts/1_measure/scripts/nfs_chain/stage_model.sh`. Edited: README.md (Task bars
verbatim, e2e estimate caveat), REPRODUCE.md sec. 0.7, environment.md (client side, Dockerfile N/A, Mooncake ionic_2, GEM source,
spec pointers), ASSETS.md (S6, S15, S16), notes.md, parts 1-6 REPRODUCE/README/ASSETS/LARGE_FILES/notes as listed in F1-F14.
F14: the empty `parts/3_forge_r1/notes_src/` was removed; `.../forge_status_capture/remeasure/` kept (empty at the NFS source
too; part 3 notes N18).
Still open (GAP, cannot be fixed from files): client image digest; inferencex-e2e source commit; how `forge/img_src` and
`research/sgl5d5` were produced; round-1 live state files unreadable by yihou (excluded from the dir hashes).

## 7. Re-verify (2026-12-04, cold read after the fixes of sec. 6)
Method: read the edited files in this packup. Recomputed local sha256/md5/cmp. Read the NFS originals with
`spur_remote.sh` (read-only: sha256sum, cat, ls only). This section is the only write. Nothing was deleted or moved.

| fix | status | evidence checked |
|---|---|---|
| F1 | PASS | `parts/6_e2e_c320/scripts/nightly_base/{run_point.sh,cru_env.sh}`: sha256 80f1b822... / a590e6a7.... These equal the NFS `ws/scripts/kit/` files (re-read) and the 12-01 packup copies. Part 6 REPRODUCE lines 11-12 name them. |
| F2 | PASS | `parts/1_measure/scripts/nfs_chain/stage_model.sh` sha256 fb73a6fa... equals the NFS file (re-read). Part 1 REPRODUCE line 26 runs `$P/scripts/measure_scripts/sync_kit_nt.sh` (the file exists), and lines 27-28 add the ssh+rsync / crusoe NFS + `spur exec` note. The scratch path is kept only as a labelled absolute "External original". |
| F3 | PASS | Part 2 REPRODUCE lines 24-29 use `$PK/../1_measure/scripts/...` and the in-kit `create_container.sh`. Parts 4 (line 59) and 5 (lines 14-15) name the in-kit copy. Its md5 is b9633303..., as stated. |
| F4 | PASS | `environment.md` "Client side" table (lines 37-45) covers the image, venv, inferencex-e2e, hf_home, dataset and tokenizer snapshot. Top REPRODUCE item 7 (lines 23-31) and `ASSETS.md` S15 are present. Checks against NFS (re-read): dataset `refs/main` = 23f152f6f0f9...; snapshot dir 314113f8a7da... exists; `client_env/freeze.txt` sha256 7de6c9d4... equals the NFS `venv-agentx/freeze.txt`. Client image digest and inferencex-e2e commit are GAP-REC (stated). |
| F5 | PASS | `gem_main_r10_src/`: `hip_gem_alloc.c` and `BUILD_CMD.txt` are cmp-identical to the 12-01 packup `patches/hip_gem_alloc/`. `conn.py`/`utils.py` are cmp-identical to the 12-01 `overlays_nightly/g2_gem_main/merged/`, and their sha256 equal the NFS `overlay/new/` files (re-read). The NFS `.so` sha256 6caaba89... matches `SOURCE.md`. Rebuild-vs-.so comparison: not done (stated). Pointers: `environment.md` lines 62-63, part 6 REPRODUCE lines 14-15, `ASSETS.md` S16. |
| F6 | PASS | Part 5 step 3 uses `$PK/parts/4_forge_r2/scripts/kit_core/stage` and `.../patches/patches` (both exist). Part 6 B1.2 points to part 5 `scripts/overlay5/`. B1.3 names `build_topk_main.sh`, `source_docs/BUILD_NOTE_topk.md` and the `yihou_n182_topk2.sh` + `topk3.sh` wrappers (all exist), and says the bare script fails. Sec. A uses absolute `aklr_e2e/{wheel,aklr_src}` paths. B3 uses `PART/scripts/e2e_kfov5/verify_kfov5.sh` (exists). B4 names `results/ledger_k5_v3182.csv` (exists). Part 6 ASSETS top-k row points to part 5. |
| F7 | PASS | `spec/{mission.md,PLAN.md,team-polls.md,watchdog.md}` are cmp-identical to the W originals; `spec/mission.md` = `parts/3_forge_r1/spec/mission.md.copy_20261204`. README (lines 9-12), environment.md (line 3), notes.md (line 3) and part 2 README (line 7) point to `spec/` plus absolute originals. environment.md lines 72 and 76 use absolute W paths. Part notes/READMEs give the copy `../../spec/team-polls.md`. In the authored .md files, no `../mission.md`, `../PLAN.md` or `../coordination/` pointer remains. |
| F8 | PASS | README lines 15-22 quote mission lines 27, 45, 14-15, 150 and 152-153. Each quote was compared with `spec/mission.md` at that line number and is character-identical. |
| F9 | PASS | environment.md line 53: Mooncake over `ionic_2`, P and D on the same node, with source files. |
| F10 | PASS | environment.md line 35: "Dockerfile: N/A: public prebuilt image pinned by digest; no image was built". |
| F11 | PASS | README line 82 labels the row ESTIMATED (running x accept / gen_tput, not a kernel timer, N3), and line 84 gives the 23.8 vs 25.4 caveat. Part 6 README lines 30-31 say the same. |
| F12 | PASS | Part 3 REPRODUCE sec. 1.0 (lines 27-35) gives the three trees and the layout. Checks on W: `prep/aiter_src` HEAD is 581579ab51ca..., origin is github ROCm/aiter, `status --porcelain` is empty, and `3rdparty/composable_kernel` is uninitialised (leading `-`). `research/sgl5d5/python` has no `.git` and is 69M. `forge/img_src/{aiter,sglang}` exists. Extraction method: GAP (stated). |
| F13 | PASS | Part 3 LARGE_FILES lines 97-98 list `aiter_src` and `sgl5d5`; part 2 LARGE_FILES line 13 cross-references them. Part 3 lines 102-114 give dir hashes for the 5 live state dirs, with the method, the counts of unreadable files excluded (85+139+138+147+101 = 610) and the du discrepancy. The hashes were not recomputed in this pass. |
| F14 | PASS | `parts/3_forge_r1/notes_src/` is absent. notes.md line 144 and part 3 ASSETS line 35 record the rmdir. `results/nfs_status/forge_status_capture/remeasure/` is kept and is empty. It is empty at the NFS source too (re-read: 0 entries), and this is recorded as part 3 notes N18. `find -type d -empty` finds only that dir. |
| minor wording | PASS | Part 4 README line 58 names part 6 for the e2e, and part 5 README line 25 names `parts/6_e2e_c320`. |

Mechanical re-checks:
- Size: `find -type f -size +4M` = 0 files, and `-size +1M` = 0 files. `du -sh` = 101M over 3,612 files. PASS.
- Secrets: regex scan over all files for `sk-ant-`, `ak-<16+>`, `ghp_`, `github_pat_`, `hf_<20+>`, `AKIA`, `xox[bp]-`, PEM private-key headers, JWT, `Bearer <16+>`, and `API_KEY|TOKEN|PASSWORD|SECRET|CUSTOM_HEADERS... = <16+>`. Every hit is a non-secret name/value: `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`, or `TOKENIZER=` with a model path/name. The new files (spec/*, client_selftest.sh, cru_env.sh, run_point.sh, freeze.txt, stage_model.sh) contain no credential values. There are no `*.pem`, `*.key` or `id_*` files; the 10 `*.env` paths are the same 6 files as before (kit_core/kit is listed twice by `find -o`). PASS.
- Dangling scratch pointers: grep of the authored .md files (README/REPRODUCE/environment/notes/ASSETS/LARGE_FILES/secrets and each part's README/REPRODUCE/ASSETS/LARGE_FILES/notes). Every actionable pointer (a step to run or a file to open) is inside the kit or absolute. Remaining workspace-relative mentions are provenance only:
  - ASSETS/LARGE_FILES location columns. Their root is defined in that file (W/L/N/K), or for the top `LARGE_FILES.md` in the top `ASSETS.md`.
  - "copied from X" remarks in parts 1, 2, 3 and 5.
  - Verbatim copied source documents (part 2 `inputs/`, `results/RESULT.orig.md`; part 5 `source_docs/`; part 1 `scripts/tool2_nt/*.md`). These keep their original relative paths by design.
  - One residual, not covered by F1-F14: `parts/5_overlay5_ab/ASSETS.md` column "local (workspace)" gives relative paths (`forge/ab_overlay5/` ...) without defining the workspace root in that file. The root is defined in the top `ASSETS.md` as W. Not edited (out of scope of this re-verify).

Re-verify verdict: F1-F14 and the minor wording item are all PASS. Still open as recorded GAPs (unchanged): client image digest; inferencex-e2e
source commit; how `forge/img_src` and `research/sgl5d5` were produced; 610 unreadable round-1 state files excluded from the dir hashes;
GEM `.so` rebuild not byte-compared; AKLR wheel (15.4 MB) referenced externally only.
