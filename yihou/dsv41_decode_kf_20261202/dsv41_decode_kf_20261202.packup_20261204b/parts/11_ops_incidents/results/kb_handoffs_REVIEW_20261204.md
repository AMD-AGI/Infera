# Adversarial review of the 5 KB handoffs (2026-12-04)

Scope: `kb_handoffs_20261204/*/content`, read-only. Reference = packup `dsv41_decode_kf_20261202.packup_20261204`
(worktree copy; commit 626535bab for the slim subset). Method: read README / items/command / summary.json of each;
spot-check >= 5 numbers per handoff against the packup source file; regex secret scan; `find -size +4M`; existence of
every packup path the commands use, in the worktree (W) and in commit 626535bab (G).

## Cross-cutting

- Files > 4 MB: none in any handoff (largest content dir 2.9 MB).
- Secrets: none found. Regex hits were false positives (`token` variables in MoE patches, the word "password" in
  `scripts/common/redact.py`). `secrets.md` copies hold names only. `~/.yihou_forge.env` is named, not copied.
- Internal names (hard-limit conflict, already self-reported by every builder): crusoe host names / Spur job ids /
  `/shared_nfs/yihou`, `/mnt/m2m_nobackup/yihou`, `/home/yihou` paths appear in all five (files containing host names:
  calibprof 5, bench-tool 9, kf-campaign 3, worksets 5, gemm 6). In README prose: calibprof 12 lines, gemm 10,
  kf-campaign 6, worksets 6, bench-tool 0. A teammate fork URL (`github.com/jiejingzhangamd/rocm-systems`) and the
  teammate's first name appear in calibprof and bench-tool. Must be stripped before promotion beyond draft.
- No handoff is cold-reproducible off crusoe: every GPU step depends on yihou-owned NFS paths (launch chain, client
  venv, kit copies) or node scripts that hard-code them. All builders disclose this, but several `items/command`
  files present placeholders (`${WORK}`) that the called scripts then ignore (details below).
- Host driver / GPU firmware / NIC / CPU not captured in any of them (disclosed).

## 1. dsv41-decode-kf-campaign

Numbers checked (all identical to the packup): round-2 S/M 1.7843/1.7555 mHC, 1.4483/1.5335 smla, min cases
(`parts/4_forge_r2/results/final_remeasure_r2.csv`); round-1 heads from `parts/3_forge_r1/results/remeasure_final/FINAL.log`;
tool3 r5 21.245->19.613 / 33.373->31.475 / 37.251->35.318 and LOO 0.734/0.708/0.561/0.222/0.189/0.124
(`parts/5_overlay5_ab/results/r5_summary.md`); overlay4 21.143->20.099 etc. (`parts/4_forge_r2/results/ab_table_abr2.md`);
round-1 B 33.284->32.221 (`parts/3_forge_r1/results/t3_abc/ab_table_abc2.md`); e2e 23.46/21.32, 34.93/31.06,
32.95/29.53, ITL 9.93/8.68, intvty 100.73/115.27, tok/s/GPU 188,194.2/192,909.4 (`parts/6_e2e_c320/results/`); per-rank
hits topk 11,760, mhc 9,324, moe 5,040, smla 4,104, moe_orig_rows 7,623 (`k5q182_kfov_hits_summary.md`); tool3
families 11.82/5.67/4.43/2.69/2.09, indexer 0.48+0.21 (HOT_OPS s2). No mismatch.

Defects:
1. `items/command t3_r5`: exports `KIT_DIR/WORK_DIR/CACHE_DIR` from `${WORK}`, then calls
   `parts/5_overlay5_ab/scripts/node_n182/yihou_n182_*.sh`, which start with `R=/mnt/m2m_nobackup/yihou/dsv41_decode_kf;
   N=/shared_nfs/yihou/...` and re-export `KIT_DIR=$R/kit_t3 WORK_DIR=$R/work_t3`. The `${WORK}` placeholder is
   silently overridden; on any other host the step writes to / reads from the original crusoe paths.
2. `items/command t3_r5` untars `$PK/parts/5_overlay5_ab/scripts/nfs_round2_kit/kit_t3.tgz` under `set -e`. That file
   exists in the worktree packup (W) but not in commit 626535bab (G), and the script itself checks out 626535bab when
   `$PK` is absent, so a cold run from the commit fails at this line. The comment documents it; the command does not
   handle it.
3. `items/command e2e` runs `$KF/e2e_kfov5/launch_kfov5*_e2e.sh` from `/shared_nfs/yihou/...` and `cd`s into the NFS
   launch chain; the handoff's own copies in `items/code/e2e_launch/` are not used, and the base launch chain
   (`go_cru_nightly.sh`, `run_point.sh`, client venv) is in neither the handoff nor the commit. Not reproducible off
   that NFS.
4. README Environment table: the s16-k5q182 server.log sha256 is truncated (`38b498b1...`, "full hash in the kit").
   The handoff should carry the full hash.
5. Round-2 base trees (`forge_r2_patches/PATCHES.md`) are "baseline + sealed workset" commits; the sealed worksets
   exist only inside NFS `forge_results.tgz` (the worksets handoff carries pre-seal copies). `r2_apply` therefore cannot
   reach the recorded base tree from the handoffs + commit alone; only the bundles (which need that exact base SHA) or
   NFS can. Self-reported as "unverified", but `r2_apply` presents it as a path.
6. `status: open` with `outcome: partial` (package enum workaround) - acceptable, noted only.

## 2. dsv41-decode-bench-tool-nightly

Numbers checked (identical): t3g_b32_l128k 33.33, t3g_b32_l300k 34.06, t3p_b32_l128k 34.96, B8/B16 L128k 21.19/25.76,
B40 37.19 (`results/t3_grid_steptime.md`); D log 34.63 / 23.63, running mean 31.8 / 11.9, ctx p50 194.9k / 160.3k
(`results/e2e_v200mp/steptime_bins.txt`); tool2 forward 31.229, roll-up/forward 0.985-0.995 (`results/t2_perop_l4k.md`);
graph counts target=draft=72 and accept 3.5694 at all 15 grid points (read from every `result_yihou.json`); sparse MLA
BLOCK_M_32 at B8/B16/B40, BLOCK_M_16 at B24/B32 (`kernel_table.txt`); deltas -3.8 / -1.6 / +1.0 / +1.4 % recomputed.

Defects:
1. The headline metric (step ms p50 over unprofiled iterations, excluding the first 3 and the profiled 38-46) has no
   saved generator in the kit or handoff (`grep steps_yihou` finds only the tool itself). `items/command` step 5 is
   labelled "step table" but only runs `kernel_table.py` (GPU family ms); it never computes the step p50 it states as
   the expected value (~33.3 ms). `t3_grid_steptime.md` cannot be regenerated by a saved command.
2. `items/command` is assembled, not run (self-reported). It also requires `${WORK}` to contain the string `yihou`
   (`common/lib.sh kit_yihou_path`) and containers labelled `owner=yihou`; a non-yihou consumer must edit the guards.
3. Success item 2 (>= 3 batch sizes) not met; status `open` is correct. HOT_OPS s3 BLOCK_M sentence contradicts the
   per-point tables (README flags it; the copied HOT_OPS.md is left uncorrected).
4. Not desensitized (host names, NFS paths, teammate name, fork URL in copied scripts/notes; self-reported).

## 3. dsv41-calibprof-c320-decode

Numbers checked: `items/result/` is byte-identical to `parts/1_measure/results/calib_v200c2/` (`diff -rq` empty).
README values match it: VERIFY 33.46 ms, MoE 11.334 / 33.9 %, collective 6.794 / 20.3 %, GEMM 4.455 / 13.3 %, DRAFT 2.67,
worst frac 0.016879 -> 0.0169, causality 0, 4 ranks x 20 steps; 75.9 % and 61.8 % recomputed. `items/kit` equals
`scripts/calibprof` plus the two added dirs.

Defects:
1. `items/command` step 7 cannot reproduce `calib_families.md`. It runs `family_remap/kernel_table.py`, which reads
   kineto `traceEvents`; the `trace-*.json` files are rocprofiler-sdk json-tool layout (parsed by `calib_trace.py`).
   `calib_families.md` has a VERIFY/DRAFT split with per-rank bs medians, which `kernel_table.py` does not produce.
   The script that wrote `calib_families.md` (and `calib_top_kernels.md`) is not in the kit, the commit or the handoff.
   The headline family shares (33.9 / 20.3 / 13.3 / 8.4 / 6.2 %) are therefore not regenerable from a saved command.
2. `calib_families.md` line 1 is a stray debug line (a python list for one MoE kernel) above the tables.
3. `items/command` step 6 reads `$OUT/smoke/validate-window.json`, which no step creates; fails under `set -e`
   (self-reported).
4. `items/command` depends on `REMOTE=~/.claude/skills/machine-pool/scripts/spur_remote.sh`, a user-local skill not in
   the handoff, and hard-codes `/mnt/m2m_nobackup/yihou/...` node paths and `/shared_nfs/yihou/...` NFS paths.
5. `items/result/summary.json` is the gate summary (no `status`/`title` fields), unlike the other four handoffs.
6. Step-2 arguments, family re-map invocation and calib_summary invocation not recorded (self-reported).
   `selftest.log` AssertionError (`"yihou" in out.parts`) unresolved.

## 4. dsv41-gemm-retune-nightly

Numbers checked (identical): A/B p50 per pass and means, deltas -0.05 / -0.35 / -0.47 / +1.03 %
(`results/ab_step_ms_p50.csv`); per-(N,K) shipped/tuned/speedup ranges for all 6 GEMMs, incl. 1.46-2.34x, 0.94-1.07x,
1.15x at M96, 1.11x at M144/156, Ms counts 9/9/9/11/9/10 (`results/tuned_vs_shipped_tile.csv`); 204 = 51 x 4 and 605
rows (`inputs/GEMM_TUNE_LIST.v2.md`); 24.58 vs 24.77 us (`RESULT.orig.md`). `sha256sum -c` of tuned family: 20/20 OK.

Defects:
1. Claim not backed per point: "B8-B32 deltas are inside the noise (A pass-to-pass spread 0.1-0.9 %)". The 0.1-0.9 %
   is the range across B. Per B, the A spread is 0.09 % at B32 (33.30/33.27) vs delta -0.47 %, and 0.23 % at B16 vs
   -0.35 %. The statement holds only if the B arm's own spread (0.8 % at B32) is taken as the noise. The README
   should state which spread it uses; the verdict (rejected) does not change.
2. `items/command` is not portable: defaults `MODEL_DIR`/`WORK` to `/mnt/m2m_nobackup/yihou/...`, hard-codes
   `W=/home/yihou/dev/git.16-19/infera.dsv41/...` for the aiter source, writes `/tmp/yihou_*`, and the `g*.sh`
   scripts hard-code node/NFS paths (self-reported as "not turnkey").
3. Reduction scripts for `ab_table.md` / `sweep_table.md` / `vs_before.md` lost; `tri_runs/` lost (self-reported).
4. Stray `/tmp/yihou_g2_files.txt` left by the builder (self-reported).

## 5. dsv41-decode-worksets-kfcap

Numbers checked: round-1 S/M 1.580/1.487, 1.423/1.490, 1.146/1.201, 1.065/1.076, 1.052/1.090 (FINAL.log); worst SNR
MoE 39.592 / incumbent 36.45, GEMM 55.472 (remeasure json, anchor.json); 5-44 / 27-96 experts, 49-61 % vs 71-79 %,
967 GB, accept 5.97-6.00 (`parts/3_forge_r1/notes.md`); 22.86 / 36.14 = 63 % recomputed from HOT_OPS calib column;
v200mp bins 1269 / 2455, 162.8k / 197.2k, running mean 25.6 (steptime_bins.txt).

Defects:
1. `summary.json` `status: "kept"` with note "worksets sealed", but the handoff ships the pre-seal staged copies
   (`gate.sealed` null, indexer `cases.json` empty; README says so). The sealed worksets exist only inside NFS
   `forge_results.tgz`. Either ship the sealed copies or downgrade the status/note.
2. `items/command` cannot complete: step 1 leaves `img_src/sglang/python` unpopulated (GAP comment), then step 2 runs
   `make_ws.py build` under `set -e`; the in-image path is unknown. The indexer `refresh` needs the 56 GB NFS chains.
3. Rounding: sparse MLA worst SNR 51.179 is printed as 51.17 (should be 51.18).
4. Mixed bases in the Takeaway: "about 63 % of decode-step GPU time (MoE 33.9 %, GEMM 13.3 %, smla 8.4 %, mHC 6.2 %,
   indexer ~3 %)" lists calibprof VERIFY-only shares (they sum to ~65 %) next to a 63 % computed over VERIFY+DRAFT
   (HOT_OPS calib column). State one basis.
5. GEMM / mHC anchor failures overridden without a measured cause (self-reported); "kept" rests on that override.
6. `tests/test_kit_cpu.py`, `launch_all.sh` and `node/` are not in the handoff (commit only; disclosed).

## Re-review (2026-12-04, read-only)

State at re-review: `/home/yihou` has ~3.0 GB free again (df 98 %). Token regex
`crsuse2|v3-[0-9]{3}|smci355|n06-33|job [0-9]{6}|/shared_nfs/yihou|/mnt/m2m_nobackup/yihou|/home/yihou|jiejing`
(text grep `grep -rIE`, binary blobs skipped).

INCIDENT (3 handoffs): during the fix pass the quota filled and in-place `open('w')` rewrites left 0-byte files.
Measured by `diff -rq` against each sealed `store/<id>/v0/content`:

| handoff | files | 0-byte | differ from v0 | 0-byte files with a non-empty v0 copy |
|---|---|---|---|---|
| dsv41-decode-kf-campaign | 218 | 164 | 161 | 161 (3 were empty in v0) |
| dsv41-decode-bench-tool-nightly | 202 | 37 | 37 + new `items/codes/regen/` | 37 |
| dsv41-calibprof-c320-decode | 65 | 29 | 29 | 29 |
| dsv41-gemm-retune-nightly | 142 | 0 | (v1 sealed) | n/a |
| dsv41-decode-worksets-kfcap | 114 | 0 | 0 (identical to v0) | n/a |

Not restored at re-review time. These three content dirs must not be checked or sealed until restored from v0
(`cp -a <v0>/content/. <handoff>/content/`) and re-fixed with temp-file + rename writes.

### Per handoff

1. dsv41-decode-kf-campaign: defects 1-5 NOT fixed, no gaps declared (README is 0 bytes). Token grep: 0 hits, not
   meaningful (161 files empty); v0 has 191 hits. Ready inputs from the fixer: full server.log sha256
   `38b498b109c29c680691bb83d1585fcf73d0e741a374367e2ce01d18c00a4004`; `kit_t3.tgz` 239,816 B sha256 `cacdbdea...1085`
   (not in commit 626535bab). No new seal.
2. dsv41-decode-bench-tool-nightly: defect 1 partly addressed (`items/codes/regen/step_table.py` added; fixer reports
   13/17 rows exact, 4 rows off by 0.01 ms, not re-verified here); defects 2-4 NOT fixed, no gaps declared (README 0
   bytes). Token grep: 0 hits, not meaningful; v0 has 94. No new seal.
3. dsv41-calibprof-c320-decode: defects 1-6 NOT fixed, no gaps declared (README 0 bytes). Token grep: 0 hits, not
   meaningful (the 36 intact files have 0 hits; v0 has 88). No new seal.
4. dsv41-gemm-retune-nightly: FIXED. v1 sealed (`47f5d014...692d`), content dir identical to `store/.../v1/content`.
   - D1: README noise table + per-B spreads (A 0.85/0.23/0.09/0.54 %, B 0.09/0.16/0.82/0.11 %); text says only B8 is
     inside noise per point; summary.json `noise_band` matches. Fixed.
   - D2: `items/command` requires `OWNER_TAG/NODE_SCRATCH/NFS_ROOT/HOME_REPO/OWNER_DIR/IMAGE` via `:?`, `/tmp/${OWNER_TAG}_*`;
     no `yihou` literal in content. Fixed (still not turnkey; declared as gap).
   - D3: lost reduction scripts and `tri_runs/` declared in README Watch out and summary.json `gaps`. Declared.
   - D4: `/tmp/yihou_g2_files.txt` (4127 B) still exists; outside the handoff, left for the user. Open, not a handoff defect.
   - Token grep: 0 hits.
5. dsv41-decode-worksets-kfcap: NOT edited (blocked by the full disk; content == v0). Defects 1, 2, 4, 5, 6 open, no
   gaps declared; `summary.json` status still `kept`. Defect 3 was a review error: the minimum `snr_db` over the 21
   cases in `remeasure_final/dsv41_sparse_mla_decode_711a5458f4.json` is 51.169 (51.179 is second-lowest), so "51.17"
   is correct; withdrawn. Token grep: 105 hits (`/shared_nfs/yihou` 35, `/home/yihou` 26, `v3-233` 11, `v3-121` 9,
   `/mnt/m2m_nobackup/yihou` 7, `v3-200` 4, `job 379261` 3, `job 379260` 2, `jiejing` 2, `crsuse2` 2, `v3-182` 1,
   `smci355` 1, `n06-33` 1, `job 377723` 1). Fixer also found `results/kfcap/routing.pt` embeds a
   `/mnt/m2m_nobackup/yihou` path in its pickle (binary; not counted by this grep) - must be declared as a gap.

Verdict: 1 of 5 handoffs (gemm) passes re-review. kf-campaign, bench-tool and calibprof are broken (truncated) and need
restore + rerun; worksets needs the rerun.

## Re-review 2 (2026-12-04, read-only)

Method: per handoff, every 0-byte file under `content` checked against its sealed `store/<id>/v0/content` copy;
`diff -rq content store/<id>/v1/content`; token grep `grep -raoE` (binary included) for
`crsuse2|v3-[0-9]{3}|smci355|n06-33|/shared_nfs/yihou|/mnt/m2m_nobackup/yihou|/home/yihou|jiejing|llying|377723|378285|379260|379261|380625|382005|37266`;
spot reads of `items/command`, README "Watch out"/"Environment", `summary.json`. `/home/yihou` free: 2.2 GB.

| handoff | files | 0-byte | 0-byte with non-empty v0 | content == v1 | token hits (text / incl. binary) |
|---|---|---|---|---|---|
| dsv41-decode-kf-campaign | 218 | 3 | 0 (3 `forge_r1_patches/.../LOG.txt`, empty in v0) | yes | 7 / 7 (all `llying`) |
| dsv41-decode-bench-tool-nightly | 202 | 0 | 0 | yes | 1 / 1 (false positive) |
| dsv41-calibprof-c320-decode | 67 | 0 | 0 | yes | 0 / 0 |
| dsv41-gemm-retune-nightly | 142 | 0 | 0 | yes | 0 / 0 |
| dsv41-decode-worksets-kfcap | 114 | 0 | 0 | yes | 0 / 1 (`routing.pt`) |

Truncation incident: resolved; no handoff has a 0-byte file whose v0 copy is non-empty.

### Per handoff

1. dsv41-decode-kf-campaign (v1 `950f151f...ad65`):
   - D1 fixed: `t3_r5` uses `items/code/overlay5/node_n182/*` (paths from `${NODE_SCRATCH:?}`/`${NFS_ROOT:?}`),
     defaults `WORK=$R` and exits 2 if `WORK != $R`. D2 fixed: `KIT_TGZ` checked via `need` + `sha256sum -c`
     (`cacdbdea...1085`). D3 fixed/declared: prerequisite checks + launcher copies; venv/dataset/GEM/NFS declared.
     D4 fixed: full server.log sha256 in README and `items/result/summary.json`. D5 fixed: `r2_apply` only prints
     routes, gap declared. D6 accepted.
   - Token hits: `llying` x7 (README:229, `items/spec/mission.md:148`, `e2e_launch/go_cru_nightly_kfov5.sh` x2,
     `e2e_launch/s3_pd_lib8_kfov5.sh` x1, `e2e_patches/go_cru_nightly_to_kfov5.diff` x2). README:229 declares
     `dsv41_llying_repro` as a kept real dir name; bench-tool and calibprof instead renamed it `dsv41_ref_repro`
     (declared there). Inconsistent across handoffs; the teammate name remains in this handoff. Open.
2. dsv41-decode-bench-tool-nightly (v1 `ed6a611d...7929`):
   - D1 addressed: `items/command` runs `codes/regen/step_table.py` before `kernel_table.py`; reconstruction and the
     4 rows off by 0.01 ms declared (not re-verified here). D2 fixed: `OWNER_TAG=${OWNER_TAG:-yihou}` in
     `items/command` and `scripts/common/lib.sh` guards (function name `kit_yihou_path` kept). D3: HOT_OPS.md
     BLOCK_M sentence corrected (32 -> 16 between B16 and B24, back to 32 at B40). D4 fixed; `## Environment` present.
   - Token hits: 1, `37266` inside the float `0.00041483096472237266` in
     `results/t3/t3g_b24_l32k/kernel_table.json` - false positive, no job id.
3. dsv41-calibprof-c320-decode (v1 `b1dc6ef0...d5f8`):
   - D1 fixed: `items/kit/family_remap/calib_families_regen.py` present, step 7 uses it (byte match reported by the
     fixer, not re-run here). D2 fixed: line 1 of `calib_families.md` is now the `## DRAFT` header. D3 fixed: step 4
     copies the smoke dir to `$OUT/smoke`. D4 fixed: `REMOTE`/`NFS_ROOT`/`NODE_SCRATCH`/`FORK_URL` required via `:?`,
     `OWNER_TAG` guard. D5 fixed: `summary.json` has `status: kept`, `title`, `kind`. D6 declared (WO5/WO6) with a
     selftest re-run log.
   - Token hits: 0.
4. dsv41-gemm-retune-nightly (v1 `47f5d014...692d`, unchanged since Re-review 1): FIXED. Token hits: 0.
   `/tmp/yihou_g2_files.txt` (4127 B) still exists outside the handoff (user decision).
5. dsv41-decode-worksets-kfcap (v1 `0a478b8c...c7fc`):
   - D1 fixed: `summary.json` status `open`, README GAP says sealed copies not shipped. D2 partly fixed, rest declared.
     D3 withdrawn (Re-review 1). D4 fixed: one basis (VERIFY+DRAFT 36.14 ms, coverage 63.3 %, `share_basis` key).
     D5, D6 declared. `summary.json` `gaps` has 7 entries.
   - Token hits: 0 in text; 1 binary hit `/mnt/m2m_nobackup/yihou` in `results/kfcap/routing.pt` (pickle), declared
     in README Watch out.

Also outside the handoffs: `/tmp/yihou_dq.txt` (61,067 B, left by the kf-campaign fixer).

Verdict: 4 of 5 pass Re-review 2 (bench-tool, calibprof, gemm, worksets). kf-campaign: all REVIEW defects fixed or
declared, but 7 `llying` hits remain (teammate name, kept as a real dir name); strip or rename as the other two
handoffs did before promotion beyond draft.
