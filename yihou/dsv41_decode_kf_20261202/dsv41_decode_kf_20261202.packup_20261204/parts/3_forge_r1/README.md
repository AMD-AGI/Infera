# Part 3: Forge round 1 (DSv4.1-Flash decode, MI355X, 2026-12-02 .. 2026-12-03)

Part of the pack-up `dsv41_decode_kf_20261202.packup_20261204` (task workspace
`/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202`, repo infera branch `dev/yihou/dsv41`,
HEAD at pack time `02a3ff5f880bb4be0e228e682e2f9b6a4557637a`; kit staged from the same HEAD `02a3ff5f8`).

## What
Round 1 of KernelForge (Hyperloom embedded KernelForge, KB option A) on five DSv4.1-Flash D-engine decode ops of the
SGLang 1.0 nightly PD deployment, plus the pieces that fed it and the first offline step-level A/B/C:

1. Workset build: template `spec/WORKSET_TEMPLATE.v2.md`; builder `scripts/kit/build/make_ws.py` (+ `entries/`, `ops/`,
   `common/wsk.py`, `briefs/`), sealed worksets + engine sources in `scripts/kit/stage/`.
2. kfcap capture (crusoe v3-121, Spur job 379260, 2026-12-03 05:40-07:00Z): real AgentX text through an in-process
   `sglang.Engine` with the D flags, hooks record MoE routing and DSA indexer chains (`scripts/kit/capture/`,
   `scripts/kit/node/ctr_kfcap.sh`). Output on crusoe NFS `kfcap_v3121/` (routing.pt copied here; 63 indexer chains
   53 GB on NFS only).
3. Campaign kit (`scripts/kit/`: `launch_all.sh`, `CHECKLIST.md`, `node/*`, `stage/*`, `wrapup/*`, `tests/*`), five
   campaigns on crusoe v3-233 (Spur job 379261), 8 h budget each, 2026-12-03 ~05:42Z -> 13:36Z.
4. Final sealed re-measure + final pack (`patches/`, `results/remeasure_final/FINAL.log`).
5. Offline tool3 A/B/C (v3-233 GPUs 0-3, L 128k, 13:50-14:30Z): A production, B overlay of round-1 mHC+smla+GEMM
   commits, C upstream aiter main 826369e9a + flydsl 0.5.5 (`scripts/t3_abc/`, `scripts/overlays/`).

## Why
Mission (`spec/mission.md.copy_20261204`): cut D-side decode TPOT at medium concurrency (D running/rank < 40, bins
S = 1-20, M = 21-40); user target 2026-12-03: decode step -30%+; per-op target 2x in the bin. Hand-off rule (11-27):
per-op < 1.5x is pack-only, [1.5, 2.0) is an E2E candidate, >= 2.0 TARGET.

## Result against the bar (first-hand: `results/remeasure_final/FINAL.log`, `results/t3_abc/ab_table_abc2.md`)
Final sealed re-measure, cumulative vs the production incumbent (aiter 581579ab / sglang 5d521f0d2a), weights = calls/step:

| op | engine HEAD | bin S | bin M | verdict vs 2x target |
|---|---|---|---|---|
| mHC boundary | bd6b9b8 (19 commits) | 1.580x (min case 1.378) | 1.487x (min 1.420) | below 2x; E2E-CANDIDATE bin S only |
| sparse MLA | 711a545 (12) | 1.423x (min 1.212) | 1.490x (min 1.457) | below 2x; pack-only |
| DSA indexer | 894edf9 (9) | 1.146x (min 1.002) | 1.201x (min 0.995) | below 2x; pack-only |
| routed MoE | 9b32018 (12) | 1.065x (min 1.021) | 1.076x (min 1.054) | below 2x; pack-only |
| dense MXFP8 GEMM | 264bf67 (9) | 1.052x (min 0.936) | 1.090x (min 0.994) | below 2x; pack-only |

No op reached 2x. Offline step A/B/C (tool3, L 128k, step ms p50, accept 3.569; single run per arm except B32 x2):

| B/rank | A production | B mHC bd6b9b8 + smla 84a287a + GEMM 264bf67 | C aiter main 826369e9a |
|---|---|---|---|
| 8 | 21.150 | 20.464 (-3.25%) | 21.061 (-0.42%) |
| 32 | 33.284 | 32.221 (-3.19%) | 32.991 (-0.88%) |
| 40 | 37.223 | 36.076 (-3.08%) | 36.960 (-0.71%) |

Against the -30% step target: -3.1..-3.3% (B) — far below. Notes on B: smla overlay engaged only at B8 (its split plan
covers rows <= 120); B used smla 84a287a, not the final 711a545; MoE/indexer not integrated in B.

## Layout
- `spec/` workset template v2 + its review, full copy of `forge/RESULT.md` (round-1 sections are lines 1-137;
  later sections belong to round 2 / e2e parts), mission.md and PLAN.md copies.
- `scripts/kit/` the campaign kit as of KIT_VERSION 2026-12-03T15:07:14Z (see notes.md N1: not the exact bytes of the
  round-1 launch), `scripts/kit_local_logs/` launch_all/setup logs (dev host), `scripts/t3_abc/` A/B/C runners,
  `scripts/overlays/` tool3 overlays (`ab_overlay2_kit_nfs` = the copy that actually ran as arm B; `ab_overlay` = earlier
  local build with other commits, see ASSETS.md;
  round-2-era `ab_overlay3_round2era`).
- `patches/` round-1 final pack (format-patch series + git bundles + README with base commit/tree), `patches/NOTES.md`.
- `results/` FINAL.log + per-commit json, REMEASURE.log (all KEEP re-measures), NFS status snapshots (anchors,
  STATUS.md, live sync small files), kfcap routing + provenance + logs, tool3 A/B/C tables + full iteration dirs.
- `large_manifest/` sha256 / size lists of what was NOT copied. `LARGE_FILES.md`, `ASSETS.md`, `notes.md`, `REPRODUCE.md`.

## Time
- 2026-12-02 ~21:00Z first kit (agent `forge`, superseded: `forge/build`, `forge/stage`); 22:12Z forge2 rebuilt the kit.
- 2026-12-03 03:46Z worksets CPU-tested; 04:20Z kit READY; 05:26Z v3-233 granted (job 379261); 05:33Z v3-121 (job 379260).
- 05:40:54Z capture start; 07:00Z capture DONE; v3-121 released ~07:15Z.
- 05:42Z first campaign (smla); MoE v4 07:12Z; indexer 07:11Z / restarts 07:55Z, 08:40Z.
- 13:36Z wrap-up; 13:37-13:39Z final re-measure; 13:50-14:30Z A/B/C (abc2); 14:34Z node cleaned; 14:40Z job cancelled.
