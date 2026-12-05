# Part 13: AKLR submission and AKLR-node validation, closing record (2026-12-04 15:56Z -> 2026-12-05 10:50Z)

**Status: CLOSED for this phase** (no node held for AKLR at pack time; mission.md 10:38Z: v3-158 cleaned and pool request r-1205114453-2d0e released).
PRs #510-#514 are still OPEN drafts with 0 comments / 0 reviews (snapshot 2026-12-05, `results/github/`).
This part closes what `../../../dsv41_decode_kf_20261202.packup_20261204b/parts/8_aklr_submission/` and
`.../parts/9_aklr_node_validation/` left IN PROGRESS. It does not repeat them: PR creation, the first review, the v3-136
history and the 6 image-forced differences are there.

Packed: 2026-12-05 ~11:20Z-11:40Z (UTC). Sources: copies listed per section; narrative = workspace `mission.md` lines
from "packup_20261204b" (2026-12-04T16:05Z) to 2026-12-05T10:40Z.

## 1. What and why
- What: (a) every AKLR c320 2P1D AgentX run after packup 04b, on the AKLR-supported image
  `lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5`
  (sglang 297e54fd, aiter 285579b6, flydsl 0.4.0; `results/nfs_results/results/crsuse2-m2m-v3-158/prep/image_stack.txt`);
  (b) the PR-head history of #510-#514 with what each commit fixed; (c) the coverage analysis and the #515 preshuffle
  finding; (d) the controlled 5-way A/B the user asked for (native vs AKLR off/on/main vs full Forge overlay without AKLR).
- Why (user decisions, mission.md): 12-04 ~10:00Z submit as AKLR draft PRs and test on the newest AKLR image; 10:34Z e2e =
  exact c320 2P1D config, only the image differs; 12-05 03:45Z append commits to the same PRs, in-process first then
  controlled c320; 12-05 ~04:45Z: KPI = AKLR latest image if the gain is good; **NO per-op 2% e2e** (AKLR's bar declared
  irrelevant by the user, who will talk to the owners); controlled A/B native vs full Forge overlay WITHOUT AKLR vs WITH
  AKLR ("if overlay >> AKLR, AKLR is the weak link and we intervene").

## 2. Result (single runs each; run-to-run spread not measured; one off/main pair differed by 1.0% tok/s/GPU, research/COVERAGE_ANALYSIS.md section 0)

### 2a. v3-158 5-way, c320, same node, same image (source `results/nfs_results/results/crsuse2-m2m-v3-158/pd/all.5way.md`,
`all.r6.off-on.md`, `all.r6.main.md`, `native.r10.native.md`, `all.r11.overlay.md`, `all.r12.overlay.md`)

| arm (run tag) | what runs on D | tok/s/GPU | TPOT p50 ms | intvty p50 | D step median run 1-20 / 21-40 / all (ms) |
|---|---|---|---|---|---|
| native (nax10) | no AKLR, no overlay | 189,254 | 9.94 | 84.30 | 22.86 / 34.06 / 32.05 |
| aklr_off (alf6) | AKLR main 13fecdce + PR merge 648f7597, all 7 PR contract ids disabled | 192,914 | 9.00 | 88.16 | 21.47 / 31.36 / 29.81 |
| aklr_on (aln6) | same, all enabled | 193,783 | 8.71 | 91.00 | 20.80 / 30.30 / 28.71 |
| aklr_main (alm6) | AKLR main 13fecdce only (no PR) | 191,489 | 9.10 | 88.34 | 21.50 / 31.38 / 29.91 |
| overlay 3-op (alk11) | Forge r3 smla 5385992 / mhc 3391e7d / gemm 02f7f9d via ab_overlay6 port, no topk, no AKLR | 198,194 | 8.03 | 97.25 | 21.56 / 28.00 / 27.06 |
| overlay 5-op (alk12) | + topk + indexer 7a52496 (flydsl 0.4.2 in D overlay), no AKLR | 198,910 | 8.05 | 97.96 | 21.41 / 28.17 / 27.08 |

Deltas vs native nax10 (computed from the table): aklr_on tok/s +2.4%, TPOT p50 -12.4%, D step 21-40 -11.0%;
overlay 5-op tok/s +5.1%, TPOT p50 -19.0%, D step 21-40 -17.3%. overlay 5-op vs aklr_on: TPOT p50 -7.6%, D step 21-40 -7.0%.
PR-only effect (aklr_on vs aklr_main): TPOT p50 -4.3%, D step 21-40 -3.4%, 1-20 -3.3%, tok/s +1.2%.
alk12 vs alk11 (adding topk + indexer): all metrics within +-0.7% (single runs; no conclusion on the indexer's e2e share).
Caveat (first-hand, see section 4): every AKLR arm on v3-158 (off/on/main) runs aiter's preshuffled MXFP8 GEMM because of
AKLR main #515; native and overlay arms do not. So "aklr_off vs native" is not a null comparison.

### 2b. Earlier AKLR c320 runs after 04b
| run | node | AKLR code | tok/s/GPU | TPOT p50 | intvty p50 | D step 1-20 / 21-40 / all | source |
|---|---|---|---|---|---|---|---|
| r3 off (alf3) | v3-221 | merge c5d8d2ae on main 43c6b8b4 (no #515), PR ids disabled | 188,346 | 9.74 | 84.39 | 22.61 / 33.54 / 31.54 | `results/nfs_results/results/crsuse2-m2m-v3-221/pd/all.r3.off-on.md` |
| r3 on (aln3) | v3-221 | same, enabled | 191,585 | 9.20 | 87.85 | 21.98 / 31.92 / 30.33 | same |
| r3 main (alm3) | v3-221 | main 43c6b8b4 only | 190,293 | 9.56 | 85.97 | 22.36 / 33.06 / 31.26 | `.../pd/all.r3.main.md`, `all.r3.3way.md` |
| r3 native smoke (nax3) | v3-221 | none | smoke only, no c320 bench | | | | `.../pd/native.r3.native.md` (empty metric table) |
| r4 on (aln4) | v3-158 | - | did not start: "model incomplete" 03:53:17Z | | | | `.../crsuse2-m2m-v3-158/pd/go_aln4.log` |
| r5 on (aln5) | v3-158 | merge c5d8d2ae (old heads, no #515), on only + AKLR_EXPORT | 192,035 | 9.19 | 87.92 | 21.99 / 31.87 / 30.22 | `.../crsuse2-m2m-v3-158/pd/all.r5.on.md`, `export/` |
| r6 off/on/main | v3-158 | see 2a | | | | | 2a |
| alk6 overlay | v3-158 | overlay6_0523 | rc=2 07:40Z, topk build failed (aiter JIT) | | | | `pd/go_alk6.log`, `results/run_dirs/s16-alk6-*/overlay_topk_build.log` |
| alk9 overlay 4-op | v3-158 | overlay6_0523 | rc=4, D died at startup 07:51:01Z | | | | `pd/go_alk9.log`; D traceback `results/run_dirs/s16-alk9-*/d0_server.log.tgz` line 574-578 |
| alk7 overlay idx-off | v3-158 | overlay6_0523_idxoff | rc=4, D died at startup 08:45:50Z | | | | `pd/go_alk7.log` |
v3-136 runs r1/r2 are in packup 04b part 9 (the NFS copy here is byte-identical, `results/nfs_results/results/crsuse2-m2m-v3-136/`).

### 2c. `aklr validate` of the merged 5 ops (audit + bench, 8 GPUs, 0.5.23 image), per op (source `results/validate_summary_v3-158.md`, generated by `scripts/tools/summarize_validate.py` from the report.md files)
| run | head / base | mhc | gemm | smla | indexer | moe |
|---|---|---|---|---|---|---|
| v3-221 15:22Z 12-04 (04b part 9) | c5d8d2ae / 43c6b8b4 | 18/21, 1.69/1.84/1.98 | 66/73, 1.00/1.20/1.73 | 30/42, 0.87/1.11/1.44 | 63/63, 1.23/2.36/7.38 | 2/21, 0.97/1.02/1.12 |
| v3-158 03:53Z (rid 4) | c5d8d2ae / report says 43c6b8b4 | 18/21, 1.69/1.85/1.98 | 68/73, 0.99/1.21/1.73 | 30/42, 0.87/1.10/1.44 | 63/63, 1.22/2.36/7.42 | 3/21, 0.97/1.03/1.11 |
| v3-158 04:55Z (rid 6, new heads) | 648f7597 / 13fecdce | **21/21**, 1.81/2.02/2.21 | 112/118, 0.91/1.22/1.75 | 25/42 (11 not_faster, 6 numeric_mismatch), 0.86/1.12/1.51 | 63/63, 1.23/2.25/8.80 | 2/21, 0.97/1.02/1.13 |
Cells: passed/workloads, speedup min/median/max (candidate vs AKLR baseline). rid 6: `validation-report.log`: 265 workloads,
42 demoted, audit 0 findings, bench passed, RESULT `validate=0 check=0`. smla rid 6 schemas are the page-128 ones (061ebd0e3);
the 6 numeric_mismatch are "accuracy 8/11" in the 11-workload round of both smla schemas (log lines [1/23], [2/23]).

### 2d. Serving on D in the "on" arm (AKLR_TRACE, distinct Points x 4 DP ranks; source `all.r6.off-on.md` and `all.r3.off-on.md`, `all.r5.on.md`)
| contract | r3 on (old heads, main 43c6b8b4) | r5 on (old heads) | r6 on (new heads, main 13fecdce) |
|---|---|---|---|
| mhc deepseek_v4_hc_boundary_norm_mxfp8 | 72 served, 12 inaccurate | 72, 12 inaccurate | **84 served**, 0 inaccurate (120 no_workload) |
| indexer plain / source / reindex | 0 / 0 / 68 | 0 / 0 / 68 | **68 / 68 / 68** |
| smla dsv4_sparse_decode | 0 points (no dispatch) | 0 | **40 served**, 32 not_qualified, 12 inaccurate, 236 no_workload |
| moe fused_moe | 8 (76 not_qualified) | 12 (72 not_qualified) | 8 (76 not_qualified) |
| gemm mxfp8_linear | 264 (n1792_k5120 only) | 272 (n1792_k5120 only) | **0 served, 0 fallback** (#515, section 4) |

## 3. PR heads (verified `gh pr view <n> -R AMD-AGI/AKLR --json headRefOid,commits` on 2026-12-05; JSON in `results/github/`; local clones `/var/tmp/yihou/aklr_pr/<op>/AKLR` have the same HEAD)
| PR | head now | commits after 04b (04b head) | what each new commit fixed (commit message, `patches/<op>/COMMITS.txt`) |
|---|---|---|---|
| #510 mhc | `ddc56a8ee` | ddc56a8ee 03:54Z (was 753e54610) | Forge round-3 kernel (302dc229 -> c422fca7, 3391e7d); M 84/144/180 compiled without FMA contraction (they were the numeric_mismatch rows). rid 6 validate: 21/21 |
| #511 gemm | `600448ee5` | 600448ee5 03:54Z (was bdd656697) | round-3 kernels; workloads 73 -> 118 incl. 47 DSpark draft rows (5 x batch); drops rows validate measured < 1.05x |
| #512 smla | `061ebd0e3` | 185aab284 15:08Z 12-04 (Baseline takes `kv_cache_layout`, the v3-136 platform_fault); f0b8c6136 04:03Z (round-3 kernel 5385992, scaled-MFMA Q.K at 180-240 rows); 59449fc40 04:03Z (route accepts sglang 0.5.23's fp8-viewed uint8 V4 pools and passes the uint8 view; missed guards now traced as out_of_contract); 061ebd0e3 04:22Z (schemas at extra_page_size 128, the D engine's compressed pool shape from a GPU probe) | r6: first smla dispatches (40 served) |
| #513 moe | `95d358ca2` | 95d358ca2 03:49Z (was 091875f20) | round-3: stage 2 BN 512 at 528 rows only; compiled only |
| #514 indexer | `9626d36fa` | 9626d36fa 03:54Z (was d37381b04) | source and plain schemas regenerated at table_columns 16452 (0.5.23 server width) instead of 16388; r6: plain/source served 68 each |
Issue #509: OPEN, 0 comments (`results/github/issue_509.json`). All 5 PRs: draft, 0 comments, 0 reviews, no labels.
Reviews of the 12-05 commits: `reviews/REVIEW_r3.md` ("no blocking defect" per mission.md 04:16Z); first review `reviews/REVIEW.md`.

## 4. AKLR main #515 preshuffle finding (first-hand)
- Code: AKLR main 13fecdce `aklr/plugins/sglang/speculative/dsv41_glue.py:41-65` (read in `/var/tmp/yihou/aklr_node/mirror`):
  on DSv4.1-Flash model init it does `os.environ.setdefault("SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE", "1")` when
  `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE` is on (default). #515 = b2bea5af, merged 2026-12-05T02:24:44Z
  (`results/github/pr_515.json`). git: b2bea5af is an ancestor of 13fecdce and of merge 648f7597 (rid 6), not of
  43c6b8b4 / c5d8d2ae (r3, r5).
- Our route: `aklr/plugins/sglang/layers/mxfp8_linear/api.py:21-33` in #511 keeps a preshuffled weight on sglang
  (OUT_OF_CONTRACT).
- Log evidence (`results/preshuffle_evidence.txt`, counted from each D server.log): lines "mxscale bpreshuffle M:..,
  N:1280, K:5120 ... untuned" = 204 in alf6/aln6/alm6 and 0 in every other run; lines containing "mxfp8_linear" =
  2906 (aln3), 2914 (aln5) vs 4 (aln6), 4 (alf6), 0 (alm6).
- Consequence: in rid 6 the GEMM PR served 0, and all AKLR arms ran aiter's preshuffled GEMM while native/overlay arms ran
  the image's default path. Not measured: aiter-preshuffled vs our kernel at the served shapes; an AKLR on-arm with
  `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0`.

## 5. Acceptance rule and the user's decision
AKLR's bar (`research/aklr_submit/aklr_process.md` lines 25-29, citing AKLR `docs/acceptance_criteria.md`): each kernel
file >= 1 workload correct and >= 1.05x over `baseline.py` (rows below are demoted: not_qualified / not_faster), plus
>= 2% end-to-end, ops off (`AKLR_DISABLE=<contract ids>`) vs on. User 2026-12-05 ~04:45Z (mission.md): do NOT run per-op 2% e2e; the user will talk to the AKLR owners. KPI = AKLR latest
image if the gain is good and not worse than nightly. Nightly comparison on the same node: not done in this phase.

## 6. Folder map
- `results/nfs_results/results/<host>/` = copy of `/shared_nfs/yihou/aklr_node_20261204/results/` (v3-136 identical to 04b,
  v3-221, v3-158 incl. pd tables, validate reports, gate_idx*, export/, logs/); `results/nfs_results/results_v3-221/` =
  NFS `results_v3-221` (differs from `results/crsuse2-m2m-v3-221` only in `combined.log`).
- `results/run_dirs/<run>/` = files <= 1 MB of the 13 run dirs (+ `-c320/bench/`) plus `d0_server.log.tgz` (D log, gzip);
  larger files: `results/run_dirs_large_files.txt` (size, sha256 for > 4 MB, NFS path).
- `results/github/` PR/issue JSON; `results/coverage/cov/` inputs of COVERAGE_ANALYSIS; `results/local_merge/` bundle heads +
  merge logs (12-05); `results/gpuburn/` burn records (incidents); `results/validate_summary_v3-158.md`; `results/preshuffle_evidence.txt`.
- `patches/<op>/` = `git format-patch 61fb0fce4..HEAD` of each PR branch, `DIFFSTAT.txt`, `COMMITS.txt`, live PR body;
  `patches/<op>/porting/` = PR body versions, round-3 port notes (`r3/README.md`, diffs), audits, scripts.
- `reviews/` REVIEW.md, REVIEW_r3.md, review AST helper scripts. `research/aklr_submit/*.md` (4 docs), `research/COVERAGE_ANALYSIS.md`.
- `scripts/kit_20261205-085319/` = AKLR node kit (NFS snapshot named in KIT_LATEST; identical to `/var/tmp/yihou/aklr_node/kit`
  at 11:2xZ by `diff -rq`); `scripts/tools/summarize_validate.py`.
- `REPRODUCE.md`, `notes.md` (incidents what/why/how), `LARGE_FILES.md`, `STATUS.md`.

## 7. Gaps
- Every e2e number is a single run; no replicate, no CI.
- No AKLR on-arm with GEMM served together with the new heads (preshuffle knob off) exists.
- alk12 indexer/topk kfov counters count graph-capture forwards per bucket, not replays (mission.md 10:40Z); per-op e2e
  share of indexer/topk not measured.
- Host driver/firmware/RDMA details of v3-158 not captured (same gap as 04b).
- Overlay dirs `overlay6_0523*` are referenced, not copied (LARGE_FILES.md); their sources belong to the Forge-overlay part.
