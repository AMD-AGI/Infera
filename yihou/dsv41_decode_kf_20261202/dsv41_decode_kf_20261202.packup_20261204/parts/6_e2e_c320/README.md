# Part 6: c320 AgentX e2e of decode-side kernels (DSv4.1-Flash, SGLang 1.0 nightly 2P1D, MI355X)

Two e2e experiments on the same benchmark (AgentX c320, FAST 1200 s profiling window, 2P1D p2d4: P0 GPUs 0,1 / P1 2,3
TP2 DPA2 EP2; D GPUs 4-7 TP4 DPA4 EP4; DSPARK block 5 with SIMULATED accept len 3.51; router sgl-router sticky).
Image `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` (digest sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d;
sglang 5d521f0d2a, aiter 581579ab). Repo infera branch dev/yihou/dsv41 HEAD 02a3ff5f880bb4be0e228e682e2f9b6a4557637a at packup.

## Bar (from mission.md)
- Task target: decode step -30%+ (user 12-03; originally interactivity +50% == step -33%). Scope = D-side decode TPOT only.
- Gate for this e2e (user 12-04 ~01:40Z; verbatim bars with line numbers: ../../README.md "Task"): tool3 step gain >= 10% -> e2e. tool3 gave -5.2..-7.7% (below); user 03:40Z
  approved the e2e anyway ("barely acceptable").

## A. 2026-12-02 AKLR existing-assets e2e (openai smci355-ccs-aus-n06-33, job 37266) -- NULL result
AKLR main 7ce3f94 + admit-targets patch; 3 portable routes fire on D (compression_metadata, hc_boundary, hc_boundary_post).
Same node, one run each: TPOT p50 9.98 (off, n633ab) vs 9.95 ms (on, n633ak), D step median 33.22 vs 33.04 ms (-0.5%),
tok/s/GPU 187,784.2 vs 187,894.8. No measurable gain; user closed the AKLR track 12-02 ~10:10Z (returns only at the final
submission). Full report: results/aklr_e2e/RESULT.md (copied verbatim).

## B. 2026-12-04 KF overlay e2e (crusoe v3-182, same node, pool request r-1204093707-ceb6) -- main result
Overlay = the five Forge round-2 best kernels (mHC, sparse MLA, dense FP8 GEMM, MoE, DSA indexer) + aiter-main MoE router
top-k, mounted on the D container only (ab_overlay5 family; overlay content is another part of this packup).

| run | arm | started (UTC) | overlay active on D? |
|---|---|---|---|
| s16-k5x182-... | X1: ab_overlay5 | 04:02 | NO (activation bug, notes.md N1) -> invalid as an overlay test, = 2nd native run |
| s16-k5a182-... | A: native | 04:53 | n/a |
| s16-k5q182-... | X2: ab_overlay5q | 06:10 | YES (D kfov dumps: all 6 ops hit in the 4 scheduler ranks) |

Headline X2 vs A (single run each, same node, identical engine/router/client commands). The "D step median" rows are
ESTIMATED from D `Decode batch` log lines (running x accept / gen_tput), not a kernel timer (notes.md N3); the
running-request mix differs between arms (X2 running mean 23.8 vs A 25.4 per rank), so bin medians include a within-bin
composition shift that was not separated:

| metric | A k5a182 | X2 k5q182 | delta |
|---|---|---|---|
| D step median, running 1-20 (ms) | 23.46 | 21.32 | -9.1% |
| D step median, running 21-40 (ms) | 34.93 | 31.06 | -11.1% |
| D step median, running 41-64 (ms) | 40.07 | 39.91 | -0.4% (outside overlay coverage) |
| D step median, all (ms) | 32.95 | 29.53 | -10.4% |
| ITL/TPOT p50 (ms) | 9.93 | 8.68 | -12.6% |
| interactivity p50 | 100.73 | 115.27 | +14.4% |
| tok/s/GPU | 188,194.2 | 192,909.4 | +2.5% |
| TTFT p50 (s) | 1.068 | 1.050 | -1.6% (context only) |
| accept len (simulated) | 3.510 | 3.509 | |

Against the bar: step -10.4% overall (-9.1% / -11.1% in the two target bins) is below the -30% task target; it is above the
>=10% e2e gate only for the 21-40 bin and the all-lines median. X1 (overlay inactive) vs A: tok/s/GPU -0.3%, ITL p50 +0.9%, intvty p50 -0.9%, D step bins +0.5..+0.7%
(two native-kernel runs on one node; TTFT p90 differs +7.7%, context only). The serving gain exceeds tool3's offline -5.2..-7.7%; cause UNKNOWN
(measurement that would answer it: per-kernel D trace X2 vs A in serving, or tool3 at serving context lengths).

Files: results/e2e_headline_v3182.md, results/e2e_step_bins_v3182.md, results/k5q182_kfov_hits_summary.md,
results/runs/ (copied small run files), results/dbg_activation/ (activation debug evidence), notes.md (traps), REPRODUCE.md.

## Gaps
- Single run per arm; spread not measured. No per-kernel profile of X2 in serving.
- The probe output of `probe_find_spec.py` (05:50Z) is not in any file found (only the script and the mission.md
  root-cause entry, "forge2, first-hand"); the file evidence for the bug is the dbg3 state dumps (done=[] in serving ranks).
- The built top-k .so and the node-local X2 kit (kit_t3/ab_overlay5q) were deleted with the node cleanup; see ASSETS.md.
- AKLR 12-02 NFS kit on openai /perf_apps was not re-checked from here (no access path used in this packup).
