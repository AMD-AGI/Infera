# DSv4.1-Flash decode KF, incremental packup 20261206 (work after packup_20261205 / infera cd9439778)

**Covers:** 2026-12-05 ~10:30Z to 2026-12-06 ~11:50Z (UTC). **Packed:** 2026-12-06 ~12:00-13:00Z.
**Status: CLOSED for this window.** No GPU job of this task is running: crusoe v3-158 released 12-05 10:39Z; openai
n04-29 (request r-1205114453-5ed9, job 37659) released 12-05 18:42Z (part 17). Node data on n04-29 left in place by user
decision (part 16 notes).

Task (root `CLAUDE.md`, `mission.md`): cut decode TPOT of SGLang PD DeepSeek-V4.1-Flash on MI355X at medium concurrency
(D running/rank < 40) by >= 2x on the top-4 decode kernels, aiming at interactivity +50%; final KPI = AKLR submission.

Previous kits (not repeated): `../dsv41_decode_kf_20261202.packup_20261204/` (parts 1-6, infera `626535bab`),
`../dsv41_decode_kf_20261202.packup_20261204b/` (parts 7-11, `d4556104f`), `../dsv41_decode_kf_20261202.packup_20261205/`
(parts 12-15 + `research_q20261205/`, `cd9439778`).

## Headline: round-3 Forge heads, in-process decode step on the 1.0 nightly image (part 16)
openai node n04-29, 2026-12-05, tool3, L128k, accept 3.51 -> 3.569 in every run.
| B/rank | A native ms | X = 6 overlays (r3 heads) ms | delta |
|---|---|---|---|
| 8 | 21.163 (1 run) | 19.368 (1) | -8.48% |
| 32 | 33.664 (2) | 31.303 (2) | -7.01% |
| 40 | 37.515 (1) | 34.814 (1) | -7.20% |
LOO B32 L128k, 3 reps per arm, arms verified by kfov hit counters: X 31.320 ms; without top-k +0.145 ms (+0.46%);
without indexer +0.174 ms (+0.56%); min-max ranges do not overlap. Sources: `parts/16_r3_tool3_openai/README.md`
(from `parts/16_r3_tool3_openai/results/results_oai/t3ab_r3o/ab_table_r3o.md` and `.../t3loo_r3n/loo_table_r3n.md`; both
recomputed from the packed step files at pack time, same numbers).

## Progress over time (each row from the cited kit; different nodes / images / heads, so compare within a row type only)
### Per-op speedup vs production (Forge, bin S / bin M)
| op | round 1 (12-03) | round 2 (12-03) | round 3 (12-04, sealed) |
|---|---|---|---|
| mHC boundary | 1.580 / 1.487 | 1.784 / 1.756 | **2.043 / 2.031** (first 2x) |
| sparse MLA | 1.423 / 1.490 | 1.448 / 1.534 | 1.522 / 1.652 |
| DSA indexer | 1.146 / 1.201 | 1.224 / 1.316 | 1.341 / 1.407 |
| MXFP8 GEMM | 1.052 / 1.090 | 1.145 / 1.166 | 1.169 / 1.182 |
| routed MoE | 1.065 / 1.076 | 1.156 / 1.140 | 1.152 / 1.147 |
Sources: packup_20261204 `parts/3_forge_r1/README.md` l.33-37, `parts/4_forge_r2/README.md` l.32-36; packup_20261205
`parts/14_forge_r3_final/README.md` section 2.
### In-process decode step, tool3 L128k (delta of X vs A at B8 / B32 / B40)
| run | heads / ops | B8 | B32 | B40 | source |
|---|---|---|---|---|---|
| A/B/C 12-03 (crusoe) | r1: mHC + smla + GEMM | -3.25% | -3.19% (33.284 -> 32.221) | -3.08% | packup_20261204 part 3 |
| overlay4 12-03 (crusoe) | r2: mHC + smla + GEMM | -4.94% | -4.56% | -4.71% | packup_20261204 part 4 |
| overlay5 r5 12-04 (crusoe v3-182) | r2: 6 ops | -7.68% | -5.69% | -5.19% | packup_20261204 part 5 |
| **r3o 12-05 (openai n04-29)** | **r3: 6 ops** | **-8.48%** | **-7.01%** | **-7.20%** | part 16 |
LOO ms saved at B32: r5 (single runs) mhc 0.734, smla 0.708, gemm 0.561, indexer 0.222, moe 0.189, topk 0.124
(packup_20261204 part 5); r3n (3 reps) indexer 0.174, topk 0.145 (part 16).
### E2E c320 AgentX 2P1D (D TP4 DPA4 EP4), tok/s/GPU and TPOT p50
| run | image | arm | tok/s/GPU | TPOT / ITL p50 ms | intvty p50 | source |
|---|---|---|---|---|---|---|
| v226nq 12-02 | 1.0 nightly | native baseline | 187,918 | 9.8 (ITL) | - | root CLAUDE.md |
| k5a182 / k5q182 12-04 | 1.0 nightly | native / overlay5 (r2, X2) | 188,194 / 192,909 (+2.5%) | 9.93 / 8.68 | 100.73 / 115.27 (+14.4%) | packup_20261204 part 6 |
| nax10 12-05 (v3-158) | 0.5.23 | native | 189,254 | 9.94 | 84.30 | packup_20261205 README |
| aln6 / alm6 12-05 | 0.5.23 | AKLR on (our PRs) / AKLR main | 193,783 / 191,489 | 8.71 / 9.10 | 91.00 / 88.34 | same |
| alk12 12-05 | 0.5.23 | full Forge overlay (r3 heads, 5 ops + top-k), no AKLR | 198,910 | 8.05 | 97.96 | same |
D step median (part 6, estimated from D log lines) X2 vs A: -10.4% overall. All e2e rows are single runs.

Bars (mission): >= 2x per op on the top-4 kernels: reached by mHC only (round 3). Interactivity +50%: best e2e so far
+16.2% (alk12 vs native on 0.5.23, packup_20261205). **Not met.**

## Parts
| part | content | status |
|---|---|---|
| [`parts/16_r3_tool3_openai/`](parts/16_r3_tool3_openai/README.md) | round-3 tool3 A/B (t3ab_r3o) + LOO (t3loo_r3n) on openai n04-29: results, runner scripts, overlay reference files, setup traps (image Id pin, top-k JIT seeding, check_hits false STOP, 4 h + 70 min idle), node data left | done |
| [`parts/17_ops_20261205b/`](parts/17_ops_20261205b/README.md) | ops log: v3-158 release, openai grant / extend / release, packup commit cd9439778, the approved 5-path scratch delete, research/q20261205 verifier corrections | done |

Top level: `REPRODUCE.md`, `environment.md`, `notes.md`, `secrets.md`, `GIT_SLIM.md` + `GIT_SLIM_FILES.txt`, `scripts/`
(`make_git_slim.py`, `secret_scan.sh`, `check_refs.py`).
