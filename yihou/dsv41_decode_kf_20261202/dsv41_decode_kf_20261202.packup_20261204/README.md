# DSv4.1-Flash decode kernel optimisation at medium concurrency (SGLang 1.0 nightly PD, MI355X)

**Ran:** 2026-12-02 ~08:20Z to 2026-12-04 ~07:15Z (UTC)
**Packed:** 2026-12-04 (this folder; six parts under `parts/`)
**Author:** yihou (agent team: lead + measure, forge/forge2, aklr-e2e, watchdog, tool ports)
**Status:** PARTIAL. No op reached 2x. The decode step improved -10.4% e2e and -5.2% to -7.7% offline, against a -30% target.
The 10% offline gate was not met; the user approved the e2e anyway.

## Task (user, 2026-12-02 ~08:20Z; decisions in `spec/mission.md`)
Spec copies in this kit: `spec/mission.md`, `spec/PLAN.md`, `spec/team-polls.md`, `spec/watchdog.md` (copied 2026-12-04;
`spec/mission.md` is byte-identical to `parts/3_forge_r1/spec/mission.md.copy_20261204`). Originals (EXTERNAL, scratch
workspace): `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/{mission.md,PLAN.md,coordination/team-polls.md,coordination/watchdog.md}`.

Success bars, verbatim from `spec/mission.md` (line numbers of that copy):
- line 27: `- Workload: "medium concurrency". Optimise DECODE-side core kernels to cut decode TPOT and raise interactivity by >= 50%.`
- line 45: `the gpu-burn skill to avoid reclaim). Target 2x per op inside the shape range.`
- lines 14-15: `- TARGET (user 2026-12-03): decode step -30%+ (adjusted from -33%/interactivity +50%); KF on 5 ops: dense FP8 GEMM, sparse MLA,`
  `mHC boundary chain, routed MoE, DSA indexer. Collectives: research workflow first (ideas for MI355X).`
- line 150: `## 2026-12-04 ~01:40Z user decision: integrate all 5 ops into tool3, gate e2e at >=10% step`
- lines 152-153: `- Integrate mHC, smla, GEMM, MoE, indexer (+ aiter-main topk) into the in-process tool3 overlay (ab_overlay5) and A/B`
  `the decode step. If step gain >= 10% -> c320 AgentX e2e. Else stop and report to the user for a decision.`

Paraphrase of the task and its evolution:
- Cut **decode TPOT** of the SGLang PD-disaggregated DeepSeek-V4.1-Flash deployment on MI355X at medium concurrency:
  D running requests per rank < 40, bins S = 1-20 and M = 21-40. ISL/OSL are capped at P90; above P90 the original kernels run.
- **FIRST PRINCIPLE (user 12-02 ~09:40Z):** the scope is D-side decode TPOT only. Overlays go on the D engine only.
  P, TTFT, router and throughput are context, not targets.
- **Baseline (fixed):** image `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201`, 2P1D, D TP4 DPA4 EP4, DSPARK block 5.
  The accept length is a SIMULATED 3.51 (`SGLANG_SIMULATE_ACC_LEN`), so TPOT is proportional to the D step time.
  AgentX c320 run v226nq: 187,918 tok/s/GPU, ITL p50 9.8 ms.
- **Targets, as they evolved:**
  - 2026-12-02: 2x per op on the top-4 decode ops, aiming at interactivity +50% (step -33%).
  - 2026-12-03 ~04:40Z: decode step -30%+. KernelForge (KF) on 5 ops: dense FP8 GEMM, sparse MLA (smla), mHC boundary chain,
    routed MoE, DSA indexer.
  - 2026-12-04 ~01:40Z: integrate all 5 ops (+ the aiter-main MoE router top-k) into tool3. A >= 10% step gain earns a c320 e2e.
- **Other user decisions:**
  - E2E only for the calibrated D profile and the final validation. D profiling must use the calibrated rocprofiler fork.
  - Collectives were deferred (12-03 ~12:10Z).
  - AKLR is out of scope until the final submission (12-02 ~10:10Z).
  - Hold the minimum number of machines.
  - Sync Forge KEEPs to NFS continuously.
  - Burn idle GPUs 6,7 only.
  - The final KPI is an AKLR submission, later.

## Timeline (UTC)
| when | what | part |
|---|---|---|
| 2026-12-02 09:00-09:50Z | Research (op shapes: verify 6B rows, draft 5B; only the indexer depends on L), plan | 1 |
| 2026-12-02 09:31-09:57Z | Existing AKLR assets e2e on openai n06-33: no gain (TPOT p50 9.95 vs 9.98 ms) | 6 (aklr_e2e) |
| 2026-12-02 11:45-13:10Z | No-GPU prep workflow (GEMM tune list, roofline, workset template) | 1, 2, 3 |
| 2026-12-02 13:10-19:15Z | crusoe v3-200: tool2/tool3 ported + parity (~3%), tool3 grid, e2e v200mp, calibprof e2e v200c2 -> HOT_OPS | 1 |
| 2026-12-02 17:45-18:35Z | GEMM retune on v3-200: no step gain, so the package was rejected | 2 |
| 2026-12-02 20:55-21:30Z | v3-200 job 378285 released unused (KF kit not ready) | 3 |
| 2026-12-03 05:26-14:40Z | Forge round 1 (v3-233; capture on v3-121 05:33-07:15Z); tool3 A/B/C | 3 |
| 2026-12-03 14:42-23:50Z | Forge round 2 (v3-233); overlay4 tool3 A/B; A-vs-C profile redo | 4 |
| 2026-12-04 ~01:40-04:06Z | overlay5 (5 ops + topk) built; tool3 r5 A/B + leave-one-out (LOO) on v3-182 | 5 |
| 2026-12-04 04:02-07:15Z | c320 e2e on v3-182: X1 (overlay inactive), A (native), activation fix, X2 (overlay5q active) | 6 |

## Results against each bar
**Per-op KernelForge vs the 2x target** (final sealed re-measure, cumulative vs production, bin S / bin M):

| op | round 1 (part 3) | round 2 (part 4) HEAD | round 2 S / M | 2x | 1.5x hand-off bar |
|---|---|---|---|---|---|
| mHC boundary | bd6b9b8 1.580 / 1.487 | 9c51a1a | 1.784 / 1.756 | no | met in both bins |
| sparse MLA | 711a545 1.423 / 1.490 | 7c59eef | 1.448 / 1.534 | no | met in bin M only |
| DSA indexer | 894edf9 1.146 / 1.201 | 607d64c | 1.224 / 1.316 | no | no |
| dense MXFP8 GEMM | 264bf67 1.052 / 1.090 | 950c607 | 1.145 / 1.166 | no | no |
| routed MoE | 9b32018 1.065 / 1.076 | 97b6aa9 | 1.156 / 1.140 | no | no |

Notes on the table:
- **mHC HEAD naming.** mission.md also names mHC e1e5921 (best in bin M, 1.749) and d472ea3 (best in bin S, 1.781).
  overlay4 used e1e5921; overlay5 used 9c51a1a.
- **GEMM retune (part 2).** The tuned package was rejected. The tile-level gain was within 0.94-1.09x; only draft wq_a gained
  1.46-2.34x, which is under 0.1% of the step. The tool3 step changed by -0.05% to -0.47% at B8-B32 and by +1.03% at B40.

**Decode step vs the -30% target and the user's 10% gate:**

| measurement | B/rank or bin | A (ms) | X (ms) | delta | -30% target | 10% gate |
|---|---|---|---|---|---|---|
| tool3 overlay4 (mHC + smla + GEMM, round 2), L128k | B8 / B32 / B40 | 21.143 / 33.315 / 37.074 | 20.099 / 31.797 / 35.329 | -4.94 / -4.56 / -4.71% | not met | not met |
| tool3 overlay5 r5 (6 ops), L128k | B8 / B32 / B40 | 21.245 / 33.373 / 37.251 | 19.613 / 31.475 / 35.318 | -7.68 / -5.69 / -5.19% | not met | not met (user approved the e2e on 12-04 03:40Z) |
| e2e c320 D step median (ESTIMATED from D `Decode batch` log lines: running x accept / gen_tput; not a kernel timer, part 6 notes N3), k5a182 vs k5q182 | running 1-20 / 21-40 / 41-64 / all | 23.46 / 34.93 / 40.07 / 32.95 | 21.32 / 31.06 / 39.91 / 29.53 | -9.1 / -11.1 / -0.4 / -10.4% | not met | in serving, >= 10% overall and in bin M |

- **e2e step caveat** (part 6 notes N3): the running-request mix differs between arms (X2 running mean 23.8 vs A 25.4 per
  rank), so the bin medians include a within-bin composition shift that was not separated.
- **Other e2e metrics** (X2 vs A, one run each, same node): ITL p50 8.68 vs 9.93 ms; interactivity p50 115.27 vs 100.73 (+14.4%);
  tok/s/GPU 192,909 vs 188,194 (+2.5%).
- **Gain gap.** The serving step gain is larger than tool3's. The cause is UNKNOWN (part 6 notes N4). Two measurements would
  answer it: a per-kernel D trace of X2 vs A, or tool3 at serving context lengths.
- **Amdahl ceiling** (part 1, calibrated e2e profile, VERIFY step 33.46 ms):
  - Op families: MoE 33.9%, collectives 20.3%, dense FP8 GEMM 13.3%, smla 8.4%, mHC 6.2%.
  - The top-4 at 2x gives -35% to -37% only if collectives are included. The compute ops alone give about -32%.

## How to reproduce
See `REPRODUCE.md`. Order: part 1 (tools + baseline) -> 2 (GEMM retune, optional) -> 3 (capture + Forge round 1) -> 4 (round 2)
-> 5 (overlay5 + tool3 A/B) -> 6 (c320 e2e).

## Folder map
| path | what |
|---|---|
| `REPRODUCE.md` | End-to-end order, pointing into each part's REPRODUCE.md |
| `environment.md` | Nodes, image digest, sglang/aiter/torch/ROCm versions, Forge/Hyperloom/AKLR commits, repo HEAD, NFS paths |
| `notes.md` | Cross-cutting traps and wrong turns (activation, stripped rank env, FlyDSL cache, running-script rule, idle release, etc.) |
| `ASSETS.md` | Merged asset inventory with single-copy flags and recommended backup actions |
| `LARGE_FILES.md` | Merged list of files not copied (> 4 MB, or logs > 1 MB); the user decides |
| `secrets.md` | Credentials needed, by name and source only |
| `parts/1_measure/` | tool2/tool3 port to 5d521f0d2a, tool3 grid, e2e v200mp, calibprof e2e v200c2, HOT_OPS (step 2) |
| `parts/2_gemm_tune/` | aiter Triton MXFP8 GEMM tile retune + tool3 A/B (step 3; rejected) |
| `parts/3_forge_r1/` | KF kit, AgentX capture (MoE routing, indexer chains), Forge round 1, tool3 A/B/C |
| `parts/4_forge_r2/` | Forge round 2 (briefs incl. DeepSelect), patch series/bundles, overlay4 A/B, A-vs-C profile redo |
| `parts/5_overlay5_ab/` | overlay5 (5 Forge ops + aiter-main topk), tool3 r5 A/B + LOO |
| `parts/6_e2e_c320/` | c320 AgentX e2e A/X1/X2 on v3-182, activation-bug debug, 12-02 AKLR e2e |

## Open items
These are recorded, not resolved:
- The cause of the serving-vs-tool3 gain gap.
- B40 regression of the GEMM retune.
- MoE B8 tool2/tool3 disagreement (11.05 vs 7.94 ms).
- A-vs-C collective +263 us/step.
- One run per arm in the e2e.
- Host driver, firmware and RDMA versions were not captured.
- The built topk `.so` is lost. It is rebuildable (part 5, REPRODUCE step 4).
