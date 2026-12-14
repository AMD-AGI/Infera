# dsv41-decode-kf-campaign: DSv4.1-Flash decode KernelForge rounds 1-3, overlay integration, c320 AgentX e2e on the nightly and AKLR 0.5.23 images, AKLR submission (MI355X)

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:d` `bottleneck:kernel` `method:kernel-forge` `model:deepseek-v4-1-flash` `engine:sglang` `hardware:mi355x` `evidence:historical`

**Source** Infera Knowledge handoff `dsv41-decode-kf-campaign` (release proposal, pending source review). This public extract preserves selected artifacts of the recorded run.

The extract retains the measured operator table, rounds and final remeasurements, C320 stage/dispatch records, AKLR validation summary, and the later leave-one-out comparison. Reproduce the decision by comparing the same operator and shape across the search, independent remeasurement and integrated arms. The served decode step estimate belongs to the recorded method. Candidate factories, downloaded libraries, deployment environments and large traces are separate dependencies.

## Purpose

Cut the decode TPOT of the SGLang 1.0 nightly PD-disaggregated DeepSeek-V4.1-Flash deployment on MI355X (gfx950) at
medium concurrency (D running requests per rank < 40; bins S = 1-20, M = 21-40; ISL/OSL capped at P90, above it the
original kernels run). Scope (user first principle, 2026-12-02): the D-side decode step only; overlays on the D engine
only; P, TTFT, router and throughput are context. Baseline (fixed): image
`lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` (sglang 5d521f0d2a, aiter 581579ab), 2P1D, D TP4 DPA4 EP4,
DSPARK block 5 with SIMULATED accept length 3.51, AgentX c320 = 187,918 tok/s/GPU, ITL p50 9.8 ms.

Success bars, verbatim from the mission file (items/spec/mission.md): "Target 2x per op inside the shape range";
"TARGET (user 2026-12-03): decode step -30%+ (adjusted from -33%/interactivity +50%); KF on 5 ops: dense FP8 GEMM,
sparse MLA, mHC boundary chain, routed MoE, DSA indexer"; and (2026-12-04 ~01:40Z) "Integrate mHC, smla, GEMM, MoE,
indexer (+ aiter-main topk) into the in-process tool3 overlay (ab_overlay5) and A/B the decode step. If step gain >=
10% -> c320 AgentX e2e. Else stop and report to the user for a decision."

Why these ops (part 1 HOT_OPS, calibrated D profile + tool3, first-hand): the step is GPU-bound (kernel busy = step
within ~1 ms, all in CUDA graphs); VERIFY is 91-92 % of it. Families at B32/L128k (tool3, ms of a 33.3 ms step):
routed MoE 11.82, collectives 5.67, dense FP8 GEMM 4.43, sparse MLA 2.69, mHC/norm 2.09, indexer 0.69. Calibrated e2e
VERIFY shares: MoE 33.9 %, collectives 20.3 %, dense FP8 GEMM 13.3 %, smla 8.4 %, mHC 6.2 %. Ceiling: top-4 at 2x
gives -35..-37 % only if collectives also get 2x; the compute families alone (64 %) at 2x give about -32 %.
Collectives were deferred by the user. Only the indexer depends on context length.

Takeaway (updated 2026-12-06): three Forge rounds on five ops. mHC reached 2x in round 3 (2.04x / 2.03x in bins S / M);
the other four did not (round 3: smla 1.52 / 1.65, indexer 1.34 / 1.41, GEMM 1.17 / 1.18, MoE 1.15 / 1.15). The
in-process decode step (tool3, B32) went -3.2 % (round 1, 3 ops, cluster A node C) -> -5.7 % (round-2 heads, 6 ops,
cluster A node D) -> -7.0 % (round-3 heads, 6 ops, cluster B node K); X-NODE: every step ran on a different node, each
A/B same-node, so compare the deltas, not one series of absolute ms. Serving c320 AgentX: on the nightly image the
round-2 overlay gave an
estimated -10.4 % D step median, interactivity p50 +14.4 %, tok/s/GPU +2.5 % (2026-12-04); on the AKLR 0.5.23 image the
round-3 overlay without MoE gave TPOT p50 -19.0 %, interactivity +16.2 %, tok/s/GPU +5.1 % vs that image's native, and
TPOT p50 8.05 vs 8.71 ms vs the AKLR "on" arm on the same node and image (2026-12-05). The two arms do not serve the
same op set: the overlay serves smla, mHC, GEMM, indexer + aiter-main topk and no MoE; AKLR on serves mHC, indexer, smla,
MoE and 0 GEMM, has no topk route, and also carries the AKLR-main infrastructure (see "Overlay vs AKLR"). Single run per
e2e arm everywhere. Overall
outcome PARTIAL: per-op 2x met by mHC only; step -30 % and interactivity +50 % not met; the e2e >= 10 % gate met on the
all-lines and running 21-40 medians. See "Progress over time" and "AKLR integration".
Transferability `[arch:gfx950]` (kernels are gfx950 Triton/FlyDSL/HIP; the overlay mechanics and
traps are engine-generic). The full kit for rounds 1-2 and the nightly e2e is infera commit `626535bab` (an internal dev branch), path
`yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204` (slim subset: files < 1 MiB, no .tgz; the
full 101 MB packup is the untracked worktree dir of that path plus NFS
`${NFS_ROOT}/dsv41_decode_kf/packup_backup_20261204/`). Round 3, the AKLR submission and the 0.5.23 e2e are in the
later kits on the same branch: `...packup_20261204b` (commit d4556104f, parts 7-11) and `...packup_20261205` (commit
cd9439778, parts 12-15, "kit-05"); the round-3 tool3 tables are copied into items/result/round3/.

## Progress over time (updated 2026-12-06)

One row per measured step of the trajectory. Times UTC. Cluster A = the Slurm-style pool used for most work, cluster B
= a second MI355X cluster (node labels as in "Environment"). "nightly" = `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201`
@ `sha256:324984b5...`; "0.5.23" = the AKLR-supported `lmsysorg/sglang:v0.5.23-rocm10-mi35x` @ `sha256:cff45eca...`.
Every e2e and most tool3 rows are single runs. The A/B inside one row is always same-node. Rows marked X-NODE ran on a
different node (or cluster) than the rows they are naturally compared with; the cell names that node.
"kit-05" = infera commit cd9439778, path `yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261205` (parts 12-15).

Per-op (Forge sealed re-measure, cumulative vs the production incumbent, bins S / M; correctness True in all):

| op | round 1 (12-03, node C) | round 2 (12-03, node C) | round 3 (12-04, node G) | 2x |
|---|---|---|---|---|
| mHC boundary | 1.580 / 1.487 | 1.784 / 1.756 | **2.043 / 2.031** | reached in round 3 |
| sparse MLA | 1.423 / 1.490 | 1.448 / 1.534 | 1.522 / 1.652 | no |
| DSA indexer | 1.146 / 1.201 | 1.224 / 1.316 | 1.341 / 1.407 | no |
| dense MXFP8 GEMM | 1.052 / 1.090 | 1.145 / 1.166 | 1.169 / 1.182 | no |
| routed MoE A8W4 | 1.065 / 1.076 | 1.156 / 1.140 | 1.152 / 1.147 | no |

Sources: items/result/round1/FINAL.log, items/result/round2/final_remeasure_r2.csv, items/result/round3/FINAL_r3.log.
X-NODE: the round-3 column ran on node G, rounds 1-2 on node C. Each cell is a ratio vs the incumbent re-measured on the
same node, but the cross-node effect on the ratios was not measured.
Round-3 heads: mHC 3391e7d, smla 5385992, indexer 7a52496, GEMM 02f7f9d, MoE 43cfc93 (all nightly image).

Decode step and serving:

| date | stage | what ran | result | where / image | source |
|---|---|---|---|---|---|
| before 12-02 | e2e reference | native, c320 AgentX, run v226nq (prior task) | 187,918 tok/s/GPU, ITL p50 9.8 ms | X-NODE: cluster A, a node not used in this campaign / nightly | items/spec/mission.md (lines 29, 67) |
| 12-03 | tool3, round 1 | mHC bd6b9b8 + smla 84a287a + GEMM 264bf67 | B32 33.284 -> 32.221 ms (**-3.19 %**); B8 -3.25 %, B40 -3.08 % | cluster A node C / nightly | items/result/round1/ab_table_abc2.md |
| 12-03 | tool3, overlay4 | 3 ops at round-2 heads | B32 33.315 -> 31.797 (**-4.56 %**); B8 -4.94 %, B40 -4.71 % | node C / nightly | items/result/round2/ab_table_abr2.md |
| 12-04 | tool3, r5 | 5 Forge round-2 heads + aiter-main topk | B32 33.373 -> 31.475 (**-5.69 %**); B8 -7.68 %, B40 -5.19 %; LOO ms saved mHC 0.734, smla 0.708, GEMM 0.561, indexer 0.222, MoE 0.189, topk 0.124 | X-NODE: cluster A node D (rows above: node C; arm A 33.373 vs 33.284 / 33.315 ms) / nightly | items/result/r5/ |
| 12-04 | e2e c320, X2 vs A | r5 overlay on D (overlay5q) | D step median all -10.4 %, ITL p50 9.93 -> 8.68 ms, interactivity +14.4 %, tok/s/GPU 188,194 -> 192,909 (+2.5 %) | node D, same node / nightly | items/result/e2e_c320/ |
| 12-04 | e2e c320, AKLR off/on | AKLR main 43c6b8b4 + our PRs (old heads, before #515) | on vs off: TPOT p50 9.74 -> 9.20 ms, tok/s/GPU 188,346 -> 191,585 | X-NODE: cluster A node I (the 12-05 six-arm row: node J) / 0.5.23 | kit-05 part 13 sec. 2b |
| 12-05 | e2e c320, six arms | native / AKLR off / on / main / Forge 3-op / Forge 5-op | tok/s/GPU 189,254 / 192,914 / 193,783 / 191,489 / 198,194 / **198,910**; TPOT p50 9.94 / 9.00 / 8.71 / 9.10 / 8.03 / **8.05** ms; interactivity 84.30 / 88.16 / 91.00 / 88.34 / 97.25 / **97.96** | cluster A node J, all six arms same node / 0.5.23; X-NODE and other image vs the 12-04 nightly e2e (node D) | items/result/e2e_0523/overlay_arms_step_bins.md (Forge arms, step bins), all.5way.md (native / AKLR arms); kit-05 part 12 README |
| 12-05 | tool3, round 3 | 5 Forge round-3 heads + aiter-main topk | B32 33.664 -> 31.303 (**-7.01 %**, 2 reps per arm); B8 21.163 -> 19.368 (-8.48 %), B40 37.515 -> 34.814 (-7.20 %), 1 rep | X-NODE: cluster B node K (rounds 1-2: cluster A nodes C / D) / nightly (repo digest checked by the run script) | items/result/round3/ab_table_r3o.md |
| 12-05 | tool3 LOO, round 3 | B32 L128k, 3 reps per arm | X 31.320 ms; X - indexer +0.174 ms (+0.56 %), X - topk +0.145 ms (+0.46 %); min-max ranges do not overlap; arm composition checked from kfov hits | X-NODE: cluster B node K (round-2 LOO: cluster A node D) / nightly | items/result/round3/loo_table_r3n.md |

Trend (read with the caveats):
- B32 in-process step: -3.19 % (round 1, 3 ops) -> -4.56 % (round-2 heads, 3 ops) -> -5.69 % (round-2 heads, 6 ops) ->
  -7.01 % (round-3 heads, 6 ops). X-NODE: the round-3 row ran on cluster B; its arm A (33.664 ms) is +0.87 % vs the
  round-2 arm A on cluster A (33.373 ms), so compare the deltas, not the absolute ms. The earlier steps are cross-node too:
  -3.19 / -4.56 % on cluster A node C (arm A 33.284 / 33.315 ms) -> -5.69 % on cluster A node D (arm A 33.373 ms).
- Single op with the largest ratio: mHC 1.58x (round 1, node C) -> 1.78x (round 2, node C) -> 2.04x (round 3, node G)
  (bin S, each vs the incumbent on the same node; X-NODE between rounds 2 and 3), the only op that crossed 2x.
- Indexer / topk LOO: 0.222 / 0.124 ms (round-2 heads, cluster A, single runs) vs 0.174 / 0.145 ms (round-3 heads, cluster B,
  3 reps). X-NODE and different heads; both stay below 0.7 % of the step.
- e2e interactivity: +14.4 % (nightly, round-2 heads incl. MoE, 12-04) and +16.2 % (0.5.23, round-3 heads without MoE,
  12-05), each vs the native arm on its own node and image. X-NODE and different images: the two gains are not one series.
- Mission bar (2x on the top-4 ops, interactivity +50 %): not met. e2e interactivity gains: +16.2 % (0.5.23 image,
  node J, vs that image's native) and +14.4 % (nightly image, node D, vs its native); X-NODE, different images and
  baselines, not ranked against each other.

## How to run

`items/command` (executable bash; `print`, `r2_apply <op> <gate>`, `t3_r5`, `e2e <job>`) walks the kit in order. It
needs the variables of "Environment" (`${WORK}`, `${IMAGE}`, `${MODEL_DIR}`, `${INFERA_REPO}` with commit 626535bab,
`${OWNER_TAG}`, `${NODE_SCRATCH}`, `${NFS_ROOT}`, `${SHARED_MODELS}`), a held 8-GPU MI355X node per GPU step, and the
Forge gateway env file (items/env/secrets.md, names only). It is not turnkey: each GPU step first checks the
NFS-staged prerequisites listed in "Watch out" and stops with `MISSING prerequisite` if one is absent. `t3_r5` runs this
handoff's copies of the node scripts (items/code/overlay5/node_n182), whose layout is fixed to
`${NODE_SCRATCH}/dsv41_decode_kf`; the command refuses a different `${WORK}` instead of silently overriding it.
`r2_apply` only prints the two apply routes (see "Watch out" for why neither reaches the recorded commits from this
handoff + the commit alone).

1. Worksets and capture (part 3). Own kit (`make_ws.py`, workset template v2) builds one sealed workset per op from the
   production sources in the image; a real-text capture (`kfcap`, in-process `sglang.Engine` with the D flags) recorded
   MoE routing and 63 DSA indexer chains (56.45 GB, NFS only) so MoE and indexer were scored on real inputs.
2. Forge (primary kernel engine). Hyperloom 7d51b4af (embedded KernelForge), AKLR KB option A (AKLR 3e4ed985,
   `harness/skills/kernel-optimization-book`), model Claude-Opus-5.5[1m] via gateway, input mode = workset, one GPU per
   campaign, five campaigns in parallel, 8 h budget each. Round 1 2026-12-03 05:42-13:36Z; round 2 15:04-23:14Z starting
   from each round-1 best (`BEST_FROM`), with per-op research briefs (DeepSelect for the indexer, aiter/amd-kernels MoE
   references). Gate = min(ceiling, worst incumbent SNR - 3 dB): indexer 20.0, MoE 30.0, smla 25.0, mHC 28.402, GEMM
   45.0 dB. Anchors failed for GEMM and mHC (workset faster than tool2 per-op); the leader accepted overrides.
   Round 3 (2026-12-04 09:36-20:02Z, node G, `MAX_HOURS=10`, from the round-2 heads): MoE and indexer started only at
   16:06Z because the capture data was not staged (WAIT_DATA, 6.5 h lost; kit fixed). Kit: kit-05 part 14.
3. Re-measure outside the search: every KEEP got a sealed independent re-measure (separate container, cumulative vs the
   production incumbent, weights = calls/step); verdicts `>= 2.0x TARGET`, `[1.5, 2.0) E2E-CANDIDATE`,
   `< 1.5x PACK-ONLY`. Forge's own search scores were not used as claims (the prepass once rewrote the MoE driver).
4. Offline step A/B with tool3 (in-process DSPARK spec step in the serving image, CUDA-graph replay, L = 131072, OSL
   256, `--accept-length 3.51`, B/rank 8 / 32 / 40, step p50): round-1 overlay (A/B/C), overlay4 (mHC e1e5921 + smla
   7c59eef + GEMM 950c607), and overlay5 with all six (r5) plus leave-one-out at B32. Round 3: `ab_overlay6` with the
   round-3 heads, cluster B node K, 2026-12-05 (A/B at B8/B32/B40, then LOO X / X-indexer / X-topk at B32, 3 reps).
5. Integration: `sitecustomize.py` overlay (items/code/overlay5, items/code/overlay5q), one `_ov_<op>.py` shim per op,
   ops chosen by `KFOV_OPS=moe,indexer,smla,mhc,gemm,topk`; each shim gates on its validated envelope and falls back
   to the original (`*_orig_*` counters); per-process state dumps (`KFOV_REPORT`) record activation, patched modules and
   hits. In serving the overlay boots through `zz_kfov5.pth` mounted into site-packages of the D container only (SGLang
   1.0 rank processes get a stripped environment, so PYTHONPATH alone does not reach them). FlyDSL runtime cache is
   isolated per arm (`FLYDSL_RUNTIME_CACHE_DIR=/cache/flydsl_kfov5`).
6. e2e A/B: AgentX c320, FAST 1200 s window, 2P1D p2d4 on one node (P0/P1 TP2 DPA2 EP2 on GPUs 0-3, D TP4 DPA4 EP4 on
   GPUs 4-7), Mooncake same node, sgl-router sticky, P HiCache ratio 1.5, MR 1024. Arms A (native) and X2 (overlay5q)
   run sequentially on the same node; engine cmd.txt, router_cmd.txt and benchmark_command.txt are byte-identical after
   tag substitution; the only arm difference is the read-only D mounts (`PD_D_VOLS`; items/code/e2e_patches).
   Mandatory activation check before an X number counts: every D scheduler rank shows `done=[1]` and hits for all six
   ops in its kfov dump. Decision rule (user): tool3 >= 10 % -> e2e; tool3 gave 5.2-7.7 % and the user approved the e2e
   anyway on 2026-12-04 03:40Z ("barely acceptable").
7. 0.5.23 six-arm e2e (2026-12-05, node J, kit-05 part 12): same c320 chain on the AKLR image, arms native / AKLR off /
   on / main / Forge 3-op / Forge 5-op run sequentially; the Forge overlay was ported to 0.5.23 (`ab_overlay6` port,
   indexer with flydsl 0.4.2 mounted in D's overlay; MoE not portable within the day: the image's aiter 285579b6 lacks
   the kernels it builds on).

## Result

Status `open` in summary.json (package enum; outcome PARTIAL, see below). Times UTC, 2026-12-02 08:20Z to 2026-12-05
18:42Z (round 3, AKLR and 0.5.23 e2e added 2026-12-06; their summary is in "Progress over time" and "AKLR integration").

Per-op, final sealed re-measure, cumulative vs production (round-2 heads; items/result/round2/final_remeasure_r2.csv;
round 1 in items/result/round1/FINAL.log; round 3 in items/result/round3/FINAL_r3.log). All re-measures report
correctness True. 2x bar: met by mHC in round 3 only.

| op | round-1 head S / M | round-2 head | round-2 S / M | min case S / M | round-3 head S / M (min case) | 2x |
|---|---|---|---|---|---|---|
| mHC boundary | bd6b9b8 1.580 / 1.487 | 9c51a1a (17 patches) | 1.784 / 1.756 | 1.640 / 1.694 | 3391e7d 2.043 / 2.031 (1.871 / 1.977) | round 3 |
| sparse MLA | 711a545 1.423 / 1.490 | 7c59eef (7) | 1.448 / 1.534 | 1.248 / 1.478 | 5385992 1.522 / 1.652 (1.327 / 1.600) | no |
| DSA indexer | 894edf9 1.146 / 1.201 | 607d64c (4) | 1.224 / 1.316 | 1.035 / 1.097 | 7a52496 1.341 / 1.407 (1.109 / 1.184) | no |
| dense MXFP8 GEMM | 264bf67 1.052 / 1.090 | 950c607 (15) | 1.145 / 1.166 | 1.001 / 0.997 | 02f7f9d 1.169 / 1.182 (1.003 / 0.996) | no |
| routed MoE A8W4 | 9b32018 1.065 / 1.076 | 97b6aa9 (9) | 1.156 / 1.140 | 1.116 / 1.115 | 43cfc93 1.152 / 1.147 (1.121 / 1.136) | no |

Patch 0001 of each round-2 series is the round-1 best squashed; mHC bin-best commits are e1e5921 (M, used in
overlay4) and d472ea3 (S); overlay5 used the HEAD 9c51a1a. The format-patch series and bundles with base trees are in
items/code/forge_r2_patches/PATCHES.md (round 1: items/code/forge_r1_patches/). Round-3 series, bundles and the kernel
sources at each head are in kit-05 part 14 (not copied here).

Decode step, offline tool3 (ms, A -> X, delta):

| overlay | B8 | B32 | B40 |
|---|---|---|---|
| round-1 B: mHC bd6b9b8 + smla 84a287a + GEMM 264bf67 | 21.150 -> 20.464 (-3.25 %) | 33.284 -> 32.221 (-3.19 %) | 37.223 -> 36.076 (-3.08 %) |
| overlay4: mHC e1e5921 + smla 7c59eef + GEMM 950c607 | 21.143 -> 20.099 (-4.94 %) | 33.315 -> 31.797 (-4.56 %) | 37.074 -> 35.329 (-4.71 %) |
| overlay5 r5: all 5 Forge heads + aiter-main topk | 21.245 -> 19.613 (-7.68 %) | 33.373 -> 31.475 (-5.69 %) | 37.251 -> 35.318 (-5.19 %) |
| ab_overlay6 r3o: 5 Forge round-3 heads + topk (cluster B, X-NODE) | 21.163 -> 19.368 (-8.48 %) | 33.664 -> 31.303 (-7.01 %) | 37.515 -> 34.814 (-7.20 %) |

r5 B32 arm A: 4 runs within 0.122 ms (0.37 %); X: 2 runs; B8/B40: 1 run each. LOO at B32 (ms saved, single runs):
mHC 0.734, smla 0.708, GEMM 0.561, indexer 0.222, MoE 0.189, topk 0.124; sum 2.538 vs measured total 1.898, not
additive. Arm C (aiter main 826369e9a drop-in) gave -0.4..-0.9 %; its only clear family change was the MoE router
top-k (316.8 -> 203.4 us/step), which is why topk joined overlay5.

e2e, c320 AgentX, same node, one run per arm (items/result/e2e_c320/). D step medians are ESTIMATED from D
`Decode batch` log lines (running x accept / gen_tput), not a kernel timer:

| metric | A s16-k5a182 (native) | X2 s16-k5q182 (overlay5q) | delta |
|---|---|---|---|
| D step median, running 1-20 (ms) | 23.46 | 21.32 | -9.1 % |
| D step median, running 21-40 (ms) | 34.93 | 31.06 | -11.1 % |
| D step median, running 41-64 (ms) | 40.07 | 39.91 | -0.4 % (outside overlay coverage) |
| D step median, all (ms) | 32.95 | 29.53 | -10.4 % |
| ITL p50 (ms) | 9.93 | 8.68 | -12.6 % |
| interactivity p50 | 100.73 | 115.27 | +14.4 % |
| tok/s/GPU | 188,194.2 | 192,909.4 | +2.5 % |
| TTFT p50 (s, context) | 1.068 | 1.050 | -1.6 % |
| accept length (simulated) | 3.510 | 3.509 | |

Engagement: all six ops hit in each of the 4 D scheduler ranks of X2 (items/result/e2e_c320/k5q182_kfov_hits_summary.md;
e.g. per rank gemm ~114k, topk 11,760, mhc_boundary 9,324, moe 5,040, smla 4,104 calls, plus fallback counters such as
moe_orig_rows 7,623 and smla_orig_untuned 4,332). A first X run (X1 s16-k5x182) had the overlay mounted but never
active; it serves as a second native run: vs A, tok/s/GPU -0.3 %, ITL p50 +0.9 %, step bins +0.5..+0.7 %.

Round 3 (items/result/round3/): B32 2 runs per arm, B8/B40 1 run; LOO at B32 3 reps per arm: X 31.320 ms, X - indexer
+0.174, X - topk +0.145 ms.

Against the bars (updated 2026-12-06): per-op 2x met by mHC only (round 3); step -30 % not met (nightly image, node D: estimated D step
median -10.4 %, round-2 overlay vs native; 0.5.23 image, node J: D step median overall 32.05 -> 27.08 ms, -15.5 %, Forge
5-op overlay vs that image's native; tool3 in-process step, round-3 heads, cluster B: -7.0..-8.5 %; each vs its own
baseline, not one series); e2e >= 10 % gate met on
the all-lines median (-10.4 %) and the running 21-40 bin (-11.1 %), not in bin 1-20 (-9.1 %). The gate before the e2e
(tool3 >= 10 %) was not met and was waived by the user. No noise band from replicates exists for the e2e, which is why
`status` is `open` rather than `kept` under this package's decision rule.

## AKLR integration (2026-12-02 -> 2026-12-05)

AKLR = the AMD kernel library/runtime that serves registered kernels inside SGLang through routes (`github.com/AMD-AGI/AKLR`).
Sources: kit-05 part 13 (PR history, validate, serving counts, #515, acceptance rule; `research/aklr_submit/*.md` inside it),
part 12 (six-arm e2e), `yihou/dsv41_decode_kf_20261202/research/q20261205/*.md` in the same commit (the "Verifier corrections"
at the end of each note override its body; they are applied below), and `research/aklr_report.md` (12-02 code read of AKLR
main 7ce3f94; workspace file, not committed).

How AKLR serves, and why most rows fall back (code read; tags from the sources):
- Dispatch serves exact Points only: a call is served when its variable-axis values equal a schema workload exactly; axes
  declared `any_size` are exempt (e.g. a KV-row axis the kernel does not depend on). No bucket/range axis on main at
  7ce3f94 (an "open top" is proposed in AKLR issue #406 / PR #430, not merged then). Our bins S / M therefore become an
  enumeration of every verify / draft row count we want served; everything else falls back by design.
- Fallback reasons seen in the D trace (`AKLR_TRACE`): `no_workload` (no schema row for that size), `out_of_contract`
  (the route declines the call, e.g. a preshuffled weight), `not_qualified` / `inaccurate` (rows that did not pass the
  speed or accuracy bar in AKLR's measurement). `aklr validate` demotes rows as `not_faster` or `numeric_mismatch`.
- Every DeepSeek-V4 SGLang route is pinned to SGLang 0.5.23; on the 1.0 nightly the hook logs the target as outside its
  version policy and SGLang's own code runs. Hence all AKLR work ran on the 0.5.23 image, and nightly numbers cannot be
  served through AKLR today.
- The upstream DSv4.1 MoE experts route takes TP only: it declines when `expert_mask` is set (EP); our D engine is EP4,
  so our MoE PR (#513) carries its own FlyDSL EP4 kernel.
- The aiter-provider path needs `aiter.plugin`, which the nightly aiter 581579ab lacks; only SGLang-side routes reach us.

How the ops were submitted (user decision 2026-12-04 ~10:00Z): one draft PR per op plus one issue, from a fork, base
`main`; issue #509 asks the maintainers about 1.0-nightly routes, the 0.5.23 path, `aiter.plugin` and the `ci:gpu` label.

| PR | op | head at 2026-12-05 | what the 12-05 commits fixed (0.5.23 porting and round 3) |
|---|---|---|---|
| #510 | mHC boundary + norm | ddc56a8ee | round-3 kernel (Forge 3391e7d); M 84 / 144 / 180 compiled without FMA contraction (they were the numeric_mismatch rows) |
| #511 | MXFP8 GEMM | 600448ee5 | round-3 kernels; workloads 73 -> 118 incl. 47 DSpark draft rows; rows validate measured < 1.05x dropped |
| #512 | sparse MLA decode | 061ebd0e3 | baseline passes `kv_cache_layout` (a GPU platform fault before); round-3 kernel 5385992; route accepts 0.5.23's float8-viewed uint8 V4 KV pools; schemas at `extra_page_size` 128 (the D engine's compressed-pool page size, from a GPU probe) |
| #513 | MoE EP4 (FlyDSL) | 95d358ca2 | round-3 stage-2 BN 512 at 528 rows only; compiled only |
| #514 | DSA indexer | 9626d36fa | plain / source schemas regenerated at `table_columns` 16452 (the 0.5.23 server width) instead of 16388 |

All five: draft, open, 0 reviews at 2026-12-05; CI lint/coverage green, GPU jobs skipped; no labels set
(a `ci:gpu` label is needed for GPU jobs per the AKLR docs; the CI data itself does not state the skip reason).
Not ported to AKLR (kit-05 part 14 sec. 4): mHC round-3 `kw2` variant (writes into its own scratch; AKLR passes caller
tensors), GEMM split-K rows (persistent arrival counters across calls; AKLR's kernel ABI keeps no state), the indexer's
round-3 top-k changes (AKLR's indexer calls aiter's top-k; no counterpart). The PR text says the 2.04x mHC number is
Forge's kernel; the ported mHC kernel was not measured separately.

Acceptance rule (AKLR `docs/acceptance_criteria.md`, read 12-04): each kernel file needs >= 1 workload correct and
>= 1.05x over its `baseline.py` (rows below are demoted); a new route, or a route that serves more cases, must also show
>= 2 % end to end with the ops off (`AKLR_DISABLE=<contract ids>`) vs on. A kernel serves only after merge -> main CI
re-measure -> the bot PR on `aklr-perf/main` merges. User decision 2026-12-05 ~04:45Z: do NOT run per-op 2 % e2e (the user
takes the bar up with the owners). Combined on vs off on node J: TPOT p50 9.00 -> 8.71 ms (-3.2 %), tok/s/GPU +0.45 %
(all five PRs together, single runs).

`aklr validate` (audit + bench, 8 GPUs, 0.5.23 image) of the merged five, latest heads (rid 6, node J, 2026-12-05;
items/result/aklr/validate_summary_nodeJ.md): passed/workloads, speedup min/median/max vs AKLR's baseline: mHC 21/21,
1.81/2.02/2.21; GEMM 112/118, 0.91/1.22/1.75; smla 25/42 (11 not_faster, 6 numeric_mismatch), 0.86/1.12/1.51; indexer
63/63, 1.23/2.25/8.80; MoE 2/21, 0.97/1.02/1.13. Audit 0 findings, RESULT `validate=0 check=0`.

Served on D in the r6 c320 "on" arm aln6 (AKLR_TRACE, distinct Points x 4 DP ranks; kit-05 part 13 sec. 2d, `all.r6.off-on.md`): mHC 84 served (0 inaccurate),
indexer plain / source / reindex 68 each, smla 40 (verify rows 48 and 72-168 only, i.e. B 8 and 12-28; 32 not_qualified at rows 6-42 and 60, 12 inaccurate at rows 180/192/240),
MoE 8 (76 not_qualified), **GEMM 0**.

AKLR main #515 (b2bea5af, merged 2026-12-05 02:24Z) is why GEMM served 0: on DSv4.1-Flash init AKLR now does
`setdefault("SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE", "1")` (switch `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE`), SGLang 0.5.23 then
stores dense FP8 weights in aiter's (16,16) shuffle and calls aiter's preshuffled GEMM, and our #511 route returns
`out_of_contract` on a preshuffled weight. Evidence: D logs count 204 "mxscale bpreshuffle ... untuned" lines (all N1280
K5120) in each AKLR arm with #515 and 0 elsewhere; "mxfp8_linear" lines 2906 / 2914 before #515 vs 4 / 4 / 0 after
(items/result/aklr/preshuffle_evidence.txt). Consequences: every AKLR arm on node J (off, on, main) runs aiter's
preshuffled GEMM while native and the Forge overlay run the image's default path, so "AKLR off" is not native (TPOT p50
-9.5 % vs native).

GEMM-to-AKLR options (research note, code read, no GPU; no measurement of ours vs aiter-preshuffled was found - supported by
search, not proven):
(a) kernel reads the preshuffled weight (B-load address remap + a `b_shuffled` contract variant; AKLR core has
`Preshuffle(tile=(16,16))`) - apples-to-apples vs the new baseline, compile/perf unverified; (b1) set
`AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0` (zero code, whole model loses preshuffle); (b2) per-(N,K) opt-out route on SGLang's
`aiter_preshuffle_supported(n, k)` for shapes our schema covers; (c) prove ours beats aiter-preshuffled at the served rows
(the missing measurement; needed by a or b); (d) scope #515 upstream to shapes without an AKLR GEMM schema. Second gate,
independent of layout: 6 of D's 11 (N,K) have no schema, and round-3 split-K rows are not ported.

Overlay vs AKLR, same node J, same image, single runs (items/result/e2e_0523/overlay_arms_step_bins.md and all.5way.md;
kit-05 part 12 README): Forge 5-op overlay (smla, mHC, GEMM,
indexer round-3 heads + aiter-main topk; no MoE; no AKLR) vs AKLR on (our 5 PRs): TPOT p50 8.05 vs 8.71 ms (-7.6 %),
tok/s/GPU 198,910 vs 193,783 (+2.6 %), D step median running 21-40 28.17 vs 30.30 ms (-7.0 %); in running 1-20 AKLR on is
lower (20.80 vs 21.41 ms). Forge 3-op (no indexer, no topk) gave 198,194 / 8.03 ms; the 3-op vs 5-op difference is not
separable from run-to-run variation (one run per arm, no replicate), and the pair also differs in flydsl 0.4.2 on sys.path, so it does not isolate indexer + topk.

Gap decomposition, running 21-40 (research/q20261205/aklr_vs_forge_gap.md; read-only analysis of the six D logs):
- Raw D step gap AKLR on - overlay = +2.13 ms; of that 0.63 ms is batch mix (the faster overlay arm ran at a lower mean
  running count, 27.81 vs 29.23). Standardized to the pooled running-count mix: 30.64 vs 29.14 ms, gap 1.50 ms.
- Exact identity from the same runs, vs native 32.62 ms (standardized): (A) Forge ops in the overlay save 3.48 ms;
  (B) AKLR-main infrastructure the overlay lacks (DSpark step glue + SGLang DSpark fold knobs, #515 preshuffled GEMM,
  AKLR-main hc kernels) saves 1.32 ms (native -> AKLR off); (C) our 5 PRs on top save 0.66 ms (off -> on).
  Gap = A - B - C = 3.48 - 1.32 - 0.66 = 1.50 ms. Bin 1-20: 1.14 - 1.20 - 0.32 = -0.38 ms (AKLR ahead).
- Verifier corrections (supersede the note's body): the "~0.5 ms smla coverage" attribution is NOT supported (AKLR off,
  which serves no smla, widens by a similar 0.71 ms from running 21-28 to 29-40); differencing on - off gives ~0.1 ms over
  the bin, so smla coverage share is unknown and likely small. The preshuffle effect (-0.8..-1.0 ms in the body) is NOT
  isolated. Only two valid noise pairs exist (AKLR off vs main, and two runs of the same old AKLR head on two nodes), both
  ~0.1 ms; no noise distribution.
- The split of B (glue/folds vs preshuffle vs main hc kernels) and the ~1 ms unattributed at running 21-28 are unknown.
  Measurements that answer them: AKLR on with `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0` (our GEMM PR then serves); an overlay
  arm with the AKLR DSpark fold knobs set; per-op `AKLR_DISABLE` arms and overlay leave-one-out on 0.5.23; 2-3 repeats per arm.

Indexer and router top-k by themselves (research/q20261205/indexer_topk_contribution.md + round-3 LOO): each is ~0.4-0.7 %
of the in-process step (LOO 0.222 / 0.124 ms with round-2 heads, cluster A node D, single runs; 0.174 / 0.145 ms with round-3 heads, cluster B
node K, 3 reps; X-NODE and different heads); the indexer's share
grows with context (1.4 % of step at B32 L32k -> 3.4 % at L300k). Verifier correction: MoE LOO (0.189 ms) is smaller than
the indexer's, so "every other op saved more" holds only for topk.

## Environment

Variables used in this handoff (defined once here; the original values are internal and not reproduced):
`${OWNER_TAG}` your own name tag (container prefix `${OWNER_TAG}-dsv41-*`, `/tmp/${OWNER_TAG}_*`, scratch-dir guard;
scripts default it with `OWNER_TAG=${OWNER_TAG:-yihou}`, the tag used in the original runs); `${NODE_SCRATCH}` your
own dir on the cluster A node local disk (docker runtime dirs must not be on NFS); `${NFS_ROOT}` your own dir on the
cluster A shared NFS; `${SHARED_MODELS}` the cluster A shared model store; `${NFS_ROOT_B}` / `${NODE_SCRATCH_B}` the
same two on cluster B (the 12-02 AKLR e2e on node F, the cluster-B branch of `s3_pd_lib8_kfov5.sh`, and the 12-05
round-3 tool3 on node K); `${LOCAL_SCRATCH}`
your own scratch on the host that assembled the kit; `${HOME_REPO}` the infera checkout that held the untracked full
packup (`${INFERA_REPO}` in items/command; directory names below it, e.g. `yihou/dsv41_decode_kf_20261202/`, are the
real paths in commit 626535bab and are kept); `${HOME_DIR}` that host's home; `${WORK}` node-local scratch;
`${IMAGE}`, `${MODEL_DIR}` as below. Nodes are labelled node A-K (A-E and G-J on cluster A; F and K on cluster B; G-K listed below), job and
pool-request ids `<job>` / `<request>`; teammates are "a teammate". Run tags and kit dir names that embed a node
label (`v200mp`, `kfcap_v3121`, `node_v3200_final`, `k5q182`, `n633ab`, `node_n182/`) are kept because they are real
names in commit 626535bab.

Hardware: MI355X (gfx950) 8-GPU nodes of a Slurm-style pool, plus a second cluster (B); rounds 1-2: one node per stage (Forge rounds on one node, capture on a
second node for ~1.5 h, overlay5 + e2e on a third); later stages on nodes G-K (below). Host kernel driver, GPU firmware, RDMA NIC/firmware, CPU/RAM were
NOT captured (gap). Serving and campaign image `${IMAGE}` = `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201`
@ `sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d`: sglang 5d521f0d2a, aiter 581579ab51ca,
torch 2.11.0+rocm10.0.0, triton 3.8.0+git669b31ac, flydsl 0.4.2, ROCm 10.0.0 (TheRock wheels), python 3.12.3. Forge:
Hyperloom 7d51b4af18a34e012e5192b9e4c32a60ff9cf1cd, AKLR 3e4ed985088574601e07766562d7a7a8d1180691 (KB option A), Claude
Code 2.1.335 on the node. topk source: aiter main 826369e9ab3fd2a52a88239122901512c6e6262d. Model `${MODEL_DIR}` =
DeepSeek-V4.1-Flash (48 safetensors, ~476 GB, copied node-local). e2e client: `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111`
(digest not recorded), agentx-harness 1.0.14 venv, dataset `semianalysisai/cc-traces-weka-062126` @ 23f152f6f0f9. Repo:
infera, an internal dev branch; work done at HEAD 02a3ff5f8 (workspace untracked then), kit committed as 626535bab.
Added 2026-12-06 (rounds 3, AKLR, 0.5.23 e2e): nodes G (cluster A, Forge round 3, 2026-12-04), H and I (cluster A, AKLR
validate and first AKLR c320 runs, 2026-12-04), J (cluster A, AKLR runs r4-r6 + six-arm e2e, 2026-12-05) and K (cluster B,
round-3 tool3, 2026-12-05). AKLR image `lmsysorg/sglang:v0.5.23-rocm10-mi35x`
@ `sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5`: sglang 297e54fd, aiter 285579b6, flydsl 0.4.0
(0.4.2 mounted in D's overlay for the Forge indexer). AKLR heads: main 13fecdce (r6 main arm), merge 648f7597 = main +
PRs #510-#514 (r6 off/on); r3/r5 arms used merge c5d8d2ae on main 43c6b8b4 (before #515). Round-3 Forge: same Hyperloom /
AKLR KB revisions as rounds 1-2. On node K the image's local id differs from the registry digest (containerd image store);
the run script checked the repo digest `324984b5...` instead.
Details, nodes, NFS paths: items/env/environment.md (kit copy, paths/hosts/ids replaced by the variables and labels
above); credentials by name only: items/env/secrets.md.

Large artefacts are not copied; they are referenced by absolute path + size + sha256 in items/result/LARGE_FILES.md.
The ones a consumer most likely needs:

| path | size | sha256 |
|---|---|---|
| `${NFS_ROOT}/dsv41_decode_kf/kfcap_v3121/` (MoE routing + 63 indexer chains) | 56,452,183,921 B, 71 files | per file in the kit, part 3 LARGE_FILES sec. A2 |
| `${NFS_ROOT}/dsv41_decode_kf/forge_status_campaigns/final_20261203/forge_results.tgz` (round 1) | 36,958,124 B | 57d786bd0865eedc0fda263386aead60169c4374985e401b6d4208282aed1c57 |
| `${NFS_ROOT}/dsv41_decode_kf/forge_status_consolidated/final_r2_20261203/forge_results.tgz` (round 2) | 27,380,019 B | f47a198036891f43a543f497153c1acdc4ea1491470f2325832ff5c3a1056926 |
| `${NFS_ROOT}/dsv41_decode_kf/node/n182_topk_build2.out` (topk build log) | 2,827,695 B | 8e113fc1c25fd69116b0e4edd6cd990178e2c0d5024f33ba9605236415b4237e |
| `${NFS_ROOT}/dsv41_vllm_pd_20261119/runs/s16-k5q182-2p1d4-stickyp2-mr1024-m085d084/` d0/server.log | 3,749,983 B | 38b498b109c29c680691bb83d1585fcf73d0e741a374367e2ce01d18c00a4004 |
| `${NFS_ROOT}/dsv41_decode_kf/round2/kit_t3.tgz` = kit `parts/5_overlay5_ab/scripts/nfs_round2_kit/kit_t3.tgz` (tool3 kit; untracked worktree copy only, not in commit 626535bab) | 239,816 B | cacdbdea962f3dd10a636f92cac4cb4e991c4b0bff27211d8058efe95a0a1085 |

## Watch out

- The namespace-package activation trap. In the D container the cwd is `/sgl-workspace`, so `sys.path[0]=''` and
  `sglang` resolves to the repo root as a namespace package (loader None); the overlay's top-level `sglang` import hook
  never fired. X1 (overlay mounted) ran natively and matched A within ~1 %. Fix: `ab_overlay5q/sitecustomize.py`
  activates on the first `sglang.*` submodule import (wrapped loader that forwards unknown attributes, since runpy calls
  `get_code()` for `-m sglang.launch_server`). tool3 ran from another cwd and was unaffected. Never trust an X number
  without per-rank hit dumps.
- SGLang 1.0 spawns rank processes with a stripped environment (no PYTHONPATH, no custom env): boot hooks through a
  `.pth` in site-packages gated by a file present only in the D container.
- Acceptance is SIMULATED (`SGLANG_SIMULATE_ACC_LEN=3.51`): these are speed numbers only; there is no end-to-end
  correctness evidence. Per-op correctness = sealed SNR / selection gates.
- One run per e2e arm; the D step is estimated from log lines; the running-request mix differs (X2 mean 23.8 vs A 25.4
  per rank), so bin medians include an unseparated composition shift.
- The serving gain (-9.1 / -11.1 %) exceeds tool3's (-5.2..-7.7 %); cause unknown. A per-kernel D trace of X2 vs A, or
  tool3 at serving context lengths, would answer it. LOO savings are not additive.
- kfov hit counters count eager and graph-capture calls, never CUDA-graph replays: they prove routing, not frequency.
- Forge: the prepass can rewrite a campaign driver (MoE rolled copies lost aiter's `is_shuffled`); only sealed
  independent re-measures count. Lanes are full copies: keep large capture data out of the engine git repo.
- Share the FlyDSL disk cache between arms and arm A can pick up overlay-compiled kernels; isolate it.
- An arm that silently falls back to image code (arm C ran image aiter once) is invalid; count imports per arm.
- The built topk `.so` and the node-local X2 kit were deleted at node cleanup; rebuild with the part 5 wrapper scripts
  (bare `build_topk_main.sh` fails: AITER_JIT_DIR triggers a core JIT build; `nm | grep -q` under pipefail exits 6).
- Never re-stage a script on NFS while it runs (Stale file handle killed a profile run, 24 min of idle GPUs).
- AKLR changes the engine outside its own ops: main #515 turns on aiter's MXFP8 preshuffle for DSv4.1-Flash by default,
  and the DSpark glue sets six SGLang fold knobs. An "AKLR off" arm is therefore not native; compare AKLR on vs off for
  the PRs, and native vs overlay for Forge. Check `mxfp8_linear` / `bpreshuffle` log lines per arm.
- On 0.5.23 the overlay's smla fallback (`*_orig_*`) still runs Forge code with aiter's default heuristic (the entry
  installs its checkout modules under the image names): "orig" there is not the image kernel.
- An overlay shim that calls an image function must match that image's signature: on 0.5.23 the topk fallback passed 9 args
  to aiter 285579b6's `topk_gating` (3-8) and killed D at startup (two arms lost).
- Forge round 3 lost 6.5 h for MoE and indexer because the capture data was not staged before launch (WAIT_DATA); check
  every campaign leaves WAIT_DATA within minutes.
- Cross-cluster tool3 numbers: arm A at B32 differed by +0.87 % between clusters (33.664 vs 33.373 ms); compare deltas
  within one node, not absolute ms across nodes.
- Not turnkey; gaps in what this handoff + commit 626535bab can reproduce (each stops `items/command` with
  `MISSING prerequisite`):
  - `t3_r5` needs NFS-staged inputs that are in neither the handoff nor the commit: `round2/ab_overlay5_stage`,
    `round2/ab_overlay5_topk`, `forge_kit/kit/round2/ab_seq_v2.sh`, `refs/aiter_main` under `${NFS_ROOT}/dsv41_decode_kf`,
    plus `kit_t3.tgz` (239,816 B, sha256 in "Environment"), which exists only in the untracked full packup. The node
    scripts fix the layout `${NODE_SCRATCH}/dsv41_decode_kf/{kit_t3,work_t3,cache_t3}`; the earlier version of the
    command exported `KIT_DIR/WORK_DIR` from `${WORK}` and then called scripts that re-exported fixed paths, so `${WORK}`
    was silently ignored. Now the command refuses a `${WORK}` that differs from that layout.
  - `e2e`: the base launch-chain scripts are in the commit (`parts/6_e2e_c320/scripts/nightly_base/`: go_cru_nightly.sh,
    launch_nt1s_yihou.sh, run_point.sh, cru_env.sh, s3_pd_*.sh; an earlier review said they were absent, which a
    `git ls-tree 626535bab` read contradicts), but the client venv (agentx-harness 1.0.14), the dataset copy, the GEM
    allocator build and the NFS directory layout they expect (`${NFS_ROOT}/dsv41_vllm_pd_20261119/{runs/chain,ws,venv-agentx}`)
    are not. Not reproduced off that NFS layout.
  - `r2_apply`: the round-2 base trees are "baseline + SEALED workset" commits; the sealed worksets exist only inside
    the NFS `forge_results.tgz` files (round 1 57d786bd..., round 2 f47a1980..., Environment table); the worksets
    handoff carries pre-seal copies. Applying the series to the recorded base tree, and unbundling (each bundle lists
    the base commit as prerequisite), is therefore UNVERIFIED from this handoff + commit. What overlay5 actually used
    on node D was `git apply` with workset paths excluded onto the unsealed stage engines (`yihou_n182_src.sh`), which
    gives the editable sources, not the recorded commit SHAs.
- Desensitized copies: hosts, job / pool-request ids, teammates' names, a teammate's fork URL and the internal NFS /
  scratch / home paths were replaced in every text file (README Environment lists the variables); scripts now read
  those paths from `${...:?}` variables and `${OWNER_TAG}`. Consequences: the `.diff` / `.patch` files under
  items/code/e2e_patches and the copies under items/code/{e2e_launch,overlay5/node_n182} are no longer byte-identical
  to the commit's originals (apply-exact originals are in commit 626535bab); the container job-id label in
  `s3_pd_lib8_kfov5.sh` is now `${SCHED_JOB_LABEL}=${SCHED_JOB_ID}` (the original used the cluster's own label key);
  commit messages inside the Forge `.patch` headers were edited (paths only), so `git am` reproduces the trees, not the
  SHAs. NOT rewritten (cannot be, or are real names): the author lines `From: <owner> <owner email>` of every Forge
  `.patch` and the objects inside the `.bundle` files (git history); the in-container mount point `/yihou/run` used by
  the launchers, `dbg_args.nul` and `zz_kfov5.pth` (the `.pth` runs in a stripped environment and cannot read
  `${OWNER_TAG}`); file and directory names that exist in commit 626535bab (`yihou_n182_*.sh`, `launch_nt1s_yihou.sh`,
  `dsv41_ref_repro`, `result_yihou.json`, the AKLR wheel local version `+g7ce3f94.yihou`, the `yihou/` workspace dir).
- Incident during the fix pass (2026-12-04): a full home quota truncated 161 files of this content dir to 0 bytes.
  All 161 were restored byte-identical from the sealed v0 copy (checked with uncached reads against v0) before any
  edit; no evidence was lost by that incident.

## Open directions

- Collectives (17-20 % of the step, includes cross-rank wait) were deferred; they are needed for -30 %.
- MoE (34-36 %) reached only 1.14-1.16x; a measured stream ceiling for its access pattern was not established.
- Unresolved: serving-vs-tool3 gain gap; MoE B8 tool2/tool3 disagreement (11.05 vs 7.94 ms); A-vs-C collective
  +263 us/step; GEMM retune B40 regression; e2e replicates.
- AKLR (2026-12-06): measure our GEMM vs aiter-preshuffled at the served rows, then an AKLR-on arm with
  `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0`; an overlay arm with AKLR's DSpark fold knobs (does term B add to the overlay?);
  smla accuracy at rows 180/192/240 and qualification at <= 60; the MoE port to 0.5.23; PR review by the AKLR owners
  (all five drafts unreviewed at 2026-12-05).

## Related

handoff:kf-overlay-integration (overlay pattern), pdx:kf-decode-overlay. Sibling dsv41 handoffs from the same task:
dsv41-calibprof-c320-decode, dsv41-decode-bench-tool-nightly, dsv41-gemm-retune-nightly.
