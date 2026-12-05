# DSv4.1-Flash decode KF, incremental packup 20261205 (work after 2026-12-04 ~15:56Z)

**Covers:** 2026-12-04 ~15:56Z to 2026-12-05 ~11:40Z (UTC). **Packed:** 2026-12-05 ~11:20-11:50Z (parts by part agents from ~11:20Z, top level and verify ~11:30-11:50Z).
**Status: CLOSED for this phase.** No GPU job of this task is running: crusoe v3-221 released 12-04 18:19Z, v3-194 released
12-04 20:03Z, v3-158 released 12-05 10:39Z (part 15). One openai request (r-1205114453-5ed9, job 37659, round-3 tool3 A/B) was
still PENDING at pack time; nothing of it ran (part 14 section 5, part 15).

Previous kits (not repeated here):
- `../dsv41_decode_kf_20261202.packup_20261204/` - parts 1-6 (measurement, tool ports, GEMM retune, Forge rounds 1-2, overlay5
  tool3 A/B, c320 e2e on the 1.0 nightly). Committed slim in infera `626535bab`.
- `../dsv41_decode_kf_20261202.packup_20261204b/` - parts 7-11 (KB handoffs, AKLR submission, AKLR node validation, Forge round
  3 IN PROGRESS, ops). Committed slim in infera `d4556104f`. Its parts 8, 9, 10 and 11 were IN PROGRESS; this kit closes them
  (table below).

## Headline: full Forge overlay WITHOUT AKLR vs native vs AKLR, same node, same image (part 12)
c320 AgentX 2P1D (P TP2 DPA2 EP2 x2, D TP4 DPA4 EP4 on GPUs 4-7, DSPARK block 5), crusoe v3-158 (Spur job 385614), image
`lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5`, 2026-12-05.
**Single runs**, sequential on one node. Source: `parts/12_forge_overlay_e2e_0523/README.md` (transcribed from
`parts/12_forge_overlay_e2e_0523/results/nfs_v3158/crsuse2-m2m-v3-158/pd/all.5way.md`, `native.r10.native.md`,
`all.r6.off-on.md`, `all.r6.main.md`, `all.r11.overlay.md`, `all.r12.overlay.md`).

| arm (tag) | what runs on D | tok/s/GPU | TPOT p50 / p90 ms | intvty p50 | D step median 1-20 / 21-40 running (ms) |
|---|---|---|---|---|---|
| native (nax10) | image kernels | 189,254 | 9.94 / 11.13 | 84.30 | 22.86 / 34.06 |
| AKLR off (alf6) | AKLR main + PR merge, our 7 PR contracts disabled | 192,914 | 9.00 / 10.58 | 88.16 | 21.47 / 31.36 |
| AKLR on (aln6) | AKLR main + our 5 PRs (#510-#514) | 193,783 | 8.71 / 10.39 | 91.00 | 20.80 / 30.30 |
| AKLR main (alm6) | AKLR main 13fecdce only | 191,489 | 9.10 / 10.62 | 88.34 | 21.50 / 31.38 |
| Forge 3-op (alk11) | smla 5385992 / mhc 3391e7d / gemm 02f7f9d overlay, no AKLR | 198,194 | 8.03 / 9.65 | 97.25 | 21.56 / 28.00 |
| **Forge 5-op (alk12)** | + router top-k (aiter main 826369e9a) + indexer 7a52496 (flydsl 0.4.2), no AKLR | **198,910** | **8.05 / 9.39** | **97.96** | 21.41 / 28.17 |

Deltas (`parts/12_forge_overlay_e2e_0523/results/arm_deltas.md`): alk12 vs native: TPOT p50 -19.0%, intvty p50 +16.2%,
tok/s/GPU +5.1%. alk12 vs AKLR on: TPOT p50 -7.6%, tok/s/GPU +2.6%. In the 1-20 bin AKLR on has the lowest median (20.80 ms).
alk11 vs alk12 are within +-0.6% on every row except TPOT p90 (-2.7%) and TTFT.

Caveats that change how the table may be read (details in part 12 README "Caveats"):
1. Single runs; run-to-run spread on this chain is not measured (one off/main pair on v3-221 differed 1.0% tok/s,
   part 13 `research/COVERAGE_ANALYSIS.md` section 0).
2. AKLR main #515 (b2bea5af) sets `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE` by default -> every AKLR arm runs aiter's preshuffled
   MXFP8 GEMM and our GEMM PR serves 0 (part 13 section 4). So "AKLR off" is not native.
3. alk11 vs alk12 also differ in flydsl (0.4.2 vs image 0.4.0) and two shim files; the clean idx-off/idx-on pair never ran.
4. kfov hit counters are eager + graph-capture counts, not replays (part 12 "Per-op overlay coverage").

Bars (mission): >= 2x on the top-4 decode kernels, aiming at interactivity +50%. This e2e: intvty p50 +16.2% vs native;
**not met.** Per-op 2x reached by mHC only (Forge r3 sealed 2.043 / 2.031, part 14). For scale only (different day, node and
image): the 1.0-nightly native control v226nq = 187,918 tok/s/GPU, ITL p50 9.8 ms (`spec/CLAUDE.root.md`).

## Parts
| part | content | closes in 04b | status |
|---|---|---|---|
| [`parts/12_forge_overlay_e2e_0523/`](parts/12_forge_overlay_e2e_0523/README.md) | **flagship**: the full Forge overlay without AKLR on the 0.5.23 image; kernel sources as overlaid, integration method (activation, routing, fallback, how to add it to any 0.5.23 D engine), the four NFS overlay dirs, node kit, e2e chain, all six arms' results and kfov hits | new (user decision 12-05 ~04:45Z) | done |
| [`parts/13_aklr_closing/`](parts/13_aklr_closing/README.md) | AKLR submission + AKLR-node validation closing record: PR heads after 04b with what each commit fixed, rid 3/5/6 A/Bs, `aklr validate` per op, serving per contract, #515 preshuffle evidence, coverage analysis, incidents | part 8 (submission) and part 9 (node validation) | closed for this phase; PRs still open drafts, 0 reviews |
| [`parts/14_forge_r3_final/`](parts/14_forge_r3_final/README.md) | Forge round 3 FINAL: sealed final re-measure, KEEP patch series + bundles, kernel sources at every round-3 HEAD, kit_r3 changes, what was not ported to 0.5.23/AKLR and why, WAIT_DATA incident | part 10 (Forge round 3) | done (Forge); round-3 tool3 A/B staged, not run |
| [`parts/15_ops_incidents_20261205/`](parts/15_ops_incidents_20261205/README.md) | node timeline (v3-221, v3-194, v3-158, openai), pool events extract, idle/incident records, rules in force | part 11 (ops) | record |

Part 7 of 04b (KB handoffs): no new work on it is recorded in `spec/mission.md` after 12-04 15:56Z; its STATUS.md still applies.

### Forge round 3 final (part 14; sealed re-measure, cumulative vs the 1.0-nightly production kernels, bin S / M)
| op | r3 HEAD | S | M | 2x |
|---|---|---|---|---|
| mHC | 3391e7d | 2.0432 | 2.0309 | reached both bins |
| sparse MLA | 5385992 | 1.5223 | 1.652 | no |
| DSA indexer | 7a52496 | 1.3409 | 1.4068 | no |
| dense MXFP8 GEMM | 02f7f9d | 1.1693 | 1.1821 | no (bin-M min case 0.9956) |
| routed MoE | 43cfc93 | 1.1522 | 1.147 | no |
Source: `parts/14_forge_r3_final/results/nfs_forge_status_r3/remeasure_final/FINAL.log`. Op-level on the nightly image; no
per-op timing of these HEADs on the 0.5.23 image exists.

### AKLR (part 13)
- PR heads (checked with `gh` 12-05): #510 mhc `ddc56a8ee`, #511 gemm `600448ee5`, #512 smla `061ebd0e3`, #513 moe `95d358ca2`,
  #514 indexer `9626d36fa`; all draft, 0 comments, 0 reviews; issue #509 0 comments (`parts/13_aklr_closing/results/github/`).
- rid 6 `aklr validate` (head 648f7597 on main 13fecdce): mhc 21/21 (median 2.02x), gemm 112/118 (1.22x), smla 25/42 (1.12x,
  6 numeric_mismatch), indexer 63/63 (2.25x), moe 2/21 (1.02x) (`parts/13_aklr_closing/results/validate_summary_v3-158.md`).
- PR-only e2e (on vs main, rid 6): TPOT p50 -4.3%, D step 21-40 -3.4%.
- User 12-05 ~04:45Z: AKLR's per-op 2% e2e rule is NOT pursued; KPI = AKLR latest image if the gain is good and not worse than
  nightly (`spec/mission.md`).

## Research answers written alongside this kit (outside the packup, same workspace)
`../research/q20261205/` (user questions 2-4 of 12-05; written by research subagents from files only, no new runs):
`gemm_to_aklr.md` (what our GEMM needs to be served by AKLR), `aklr_vs_forge_gap.md` (alk12 vs aln6 gap decomposition),
`indexer_topk_contribution.md` (indexer/top-k A/B status and share). They cite this kit's parts.

## Navigation
- `REPRODUCE.md`: zero-to-result for the alk12 number first, then an index into each part's REPRODUCE.
- `environment.md`: images with digests, sglang/aiter/flydsl/AKLR commits, nodes, what was not captured.
- `secrets.md`: names and sources only. `notes.md`: top traps of 12-04/12-05.
- `LARGE_FILES.md`: aggregate of what was not copied. `GIT_SLIM.md` + `GIT_SLIM_FILES.txt`: the subset to commit.
- `VERIFY_REPORT.md`: cold-read pass of this kit. `scripts/`: `make_git_slim.py` (slim list), `check_refs.py` (dangling-path finder), `secret_scan.sh` (file names only).
- `spec/`: `mission.md`, `PLAN.md`, `team-polls.md` (copies of the workspace files, sha256 equal at copy time 12-05 ~11:30Z) and
  `CLAUDE.root.md` (the task's root CLAUDE.md, `infera.dsv41/CLAUDE.md`).

## Gaps (top level)
- Every e2e number is a single run; no replicate, no CI.
- No AKLR on-arm with GEMM served (knob `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0`) together with the new heads.
- Indexer / top-k e2e share: not separable (alk12 vs alk11 within single-run range; clean pair not run).
- No nightly-image run on the same node for the KPI rule "not worse than nightly".
- No round-3 tool3 decode-step number (openai job pending).
- Host driver/firmware/RDMA details not captured for v3-158, v3-221, v3-136, v3-194.
- Part 12 holds an accidental ~254 MB copy (`integration/nfs_overlays/overlay6_0523_idxoff/flydsl042/`); excluded from the git
  slim set; deleting it needs the user's OK (not deleted). Scratch files written outside the kit by part agents are listed in
  `notes.md`.
