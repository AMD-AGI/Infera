# Gap: full Forge overlay (no AKLR, alk12) vs AKLR on with our 5 PRs (aln6), c320, v3-158, 0.5.23 image

Written 2026-12-05 ~11:30Z. Single runs everywhere. Read-only analysis of NFS run logs; no GPU work.

## 1. Answer (inverted pyramid)

- **Measured gap.** alk12 vs aln6: TPOT p50 8.05 vs 8.71 ms (+0.66 ms for AKLR), tok/s/GPU 198,910 vs 193,783 (-2.6% for AKLR).
  D step median, running 21-40: 28.17 vs 30.30 ms (+2.13 ms for AKLR). Running 1-20: 21.41 vs 20.80 ms (AKLR is 0.61 ms FASTER).
- **About 0.6 ms of the 2.13 ms is batch mix, not kernels.** Inside the 21-40 bin the overlay arm ran at a lower mean
  #running-req (27.81 vs 29.23). Standardized to one common running-req distribution, the per-step gap is **1.50 ms**
  (29.14 vs 30.64) in 21-40 and **-0.38 ms** (20.95 vs 20.57, AKLR faster) in 1-20.
  The mix shift follows from the faster D in a closed loop, so the raw TPOT gap is what users see. The 1.50 ms is the kernel-side gap at equal batch.
- **Exact three-term decomposition (bin 21-40, standardized, same node v3-158, vs native nax10 32.62 ms):**
  - (A) Forge ops in the overlay save **3.48 ms** (nax10 -> alk12).
  - (B) AKLR *main* infrastructure that the overlay does NOT have saves **1.32 ms** (nax10 -> alf6).
    It is in every AKLR arm (off/on/main): DSpark step glue + SGLang DSpark host folds, preshuffled aiter MXFP8 GEMM
    (#515), and AKLR-main hc_boundary/hc_boundary_post kernels.
  - (C) Our 5 PRs on top of AKLR save only **0.66 ms** (alf6 -> aln6).
  - Gap = A - B - C = 3.48 - 1.32 - 0.66 = **1.50 ms**. In bin 1-20 the same identity gives 1.14 - 1.20 - 0.32 = **-0.38 ms**.
- **So the gap is "PR coverage deficit (A - C = 2.82 ms) partly offset by AKLR-main gains we lack (B = 1.32 ms)".** Per op,
  ranked by evidence:
  1. **smla coverage, about 0.5 ms (estimate, strongest per-op evidence).** AKLR serves smla only at verify rows 48 and 72-168
     (B 8, 12-28). It falls back at 180/192/240 (B 30/32/40, `inaccurate`) and at 6-42 and 60 (`not_qualified`). The overlay
     serves every row 6-240. The per-sub-bin gap is 0.99 ms at running 21-28 (both serve smla) and 1.91 ms at running 29-40
     (only the overlay serves smla). The extra 0.92 ms over about 53% of the bin's steps is about 0.5 ms over the whole bin.
  2. **GEMM: unknown sign, probably the largest open item.** The overlay serves Forge GEMM on non-preshuffled weights. AKLR serves
     0 Forge GEMM and runs aiter's preshuffled GEMM (#515). Same-node aln5 -> aln6 (preshuffle on, Forge n1792 GEMM lost,
     newer PR heads) is -0.83 ms, and cross-node alf3 -> alf6 is -0.97 ms. So preshuffle alone is plausibly about -0.8 to
     -1.0 ms, which is the same order as the Forge GEMM estimate (about 0.7 ms). Not separated.
  3. **The remaining 0.99 ms at running 21-28 is not attributed.** In that range both arms serve smla, mHC and indexer.
     Candidates: GEMM (item 2), smla kernel version (AKLR f0b8c613 vs overlay 5385992), mHC kernel/coverage differences.
  4. **About 0 for indexer + top-k + flydsl 0.4.2 together.** alk11 (no indexer, no top-k) vs alk12 (both, flydsl 0.4.2):
     29.04 vs 29.14 ms standardized, raw 28.00 vs 28.17. Both AKLR and the overlay serve the indexer at every decode row.
  5. **About 0 for MoE.** AKLR fused_moe is served at only 2 points per rank (n_tokens 24, 528); 19 are `not_qualified`.
     The overlay has no MoE.
  6. **Not measurable here: AKLR dispatch overhead.** The decode forwards are CUDA graphs, so AKLR's per-call Python dispatch
     runs at capture, not per replay (code/HOT_OPS read). Any eager-path cost is folded into term B and is not separable.
- **Noise floor (two observations only):** off vs main 31.30 vs 31.31 (same node, nearly identical code). aln3 (v3-221) vs aln5
  (v3-158), same AKLR head c5d8d2ae: 31.58 vs 31.47. alk11 vs alk12: 29.04 vs 29.14. So about 0.1 ms per pair. That is two
  points, not a noise distribution.

## 2. Table (ms per D step; "std" = standardized to the pooled running-req mix of the 6 v3-158 runs)

| component | evidence (section 3) | bin 21-40 (std) | bin 1-20 (std) | confidence | experiment that pins it |
|---|---|---|---|---|---|
| Measured gap aln6 - alk12 (raw median) | E1 | +2.13 | -0.61 | first-hand | - |
| of which batch-mix shift | E2 | +0.63 | -0.23 | first-hand (computation) | - |
| Kernel-side gap at equal mix | E2 | **+1.50** | **-0.38** | first-hand | - |
| (A) overlay Forge ops vs native | E2 | -3.48 | -1.14 | first-hand | - |
| (B) AKLR main infra (glue + folds + preshuffle GEMM + main hc) vs native | E2, E4 | -1.32 | -1.20 | first-hand (sum); split unknown | AKLR off arm with `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0`; then also `AKLR_SGLANG_DSV41_DSPARK_FOLDS=0` and `AKLR_SGLANG_DSV41_GLUE=0` |
| (C) our 5 PRs over AKLR off | E2 | -0.66 | -0.32 | first-hand | per-op `AKLR_DISABLE=<contract>` arms |
| 1 smla coverage (AKLR misses rows 180/192/240, 6-42, 60) | E3, E5 | ~+0.5 | unknown (AKLR is faster overall in 1-20) | estimate (sub-bin) | AKLR on with the smla 180/192/240 accuracy fixed or forced; or overlay with smla limited to AKLR's served rows |
| 2 GEMM: Forge (overlay) vs aiter preshuffled (AKLR) | E4, E6 | unknown, plausibly -0.3..+0.3 | unknown | estimate | (a) AKLR on with `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0` (Forge GEMM PR then serves); (b) overlay arm with `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE=1` and the GEMM op off |
| 3 unattributed at running 21-28 (both serve smla) | E3 | ~+1.0 (in that sub-bin) | - | first-hand (number), cause unknown | overlay LOO per op on 0.5.23 (mhc / smla / gemm off one at a time) + per-kernel D trace of aln6 vs alk12 |
| 4 indexer + top-k + flydsl 0.4.2 (overlay) | E2 | ~0 (+0.10, within noise) | ~0 (-0.06) | first-hand, single pair | repeat alk11/alk12 |
| 5 MoE (AKLR only, 2 points) | E5 | ~0 | ~0 | estimate | `AKLR_DISABLE=fused_moe@1.0` arm |
| 6 mHC (both serve all rows; different heads, AKLR also has main hc kernels) | E5, E6 | unknown, inside item 3 | unknown | - | `AKLR_DISABLE=deepseek_v4_hc_boundary_norm_mxfp8@1.0` arm + overlay LOO -mhc |
| 7 AKLR dispatch overhead | E7 | not separable (in B) | - | code read only | - |
| 8 run-to-run noise | E8 | ~0.1 per pair (2 obs.) | ~0.1-0.4 | first-hand, 2-3 pairs | 2-3 repeats per arm |
| Sum of attributed (1 + 4 + 5) vs kernel-side gap | - | ~0.6 of 1.50 | - | - | - |
| **Residual (mostly GEMM + kernel-version + mHC, unseparated)** | - | **~0.9** | - | - | the experiments in rows 2, 3, 6 |

The three-term identity A - B - C is exact by construction, from the same five runs. The per-op rows 1-8 are not additive
and are not exact. They show where the 1.50 ms can come from.

## 3. Evidence

All runs: crusoe v3-158 (Spur job 385614), image `lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca...`, c320 AgentX 2P1D
(D TP4 DPA4 EP4, GPUs 4-7, DSPARK block 5), 1200 s profiling window. Summaries:
`/shared_nfs/yihou/aklr_node_20261204/results/crsuse2-m2m-v3-158/pd/{all.5way.md, all.r6.3way.md, all.r6.off-on.md,
all.r6.main.md, native.r10.native.md, all.r11.overlay.md, all.r12.overlay.md}`. Run dirs:
`/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-<arm>-2p1d4-stickyp2-mr1024-m085d084{,-c320}/`.

**E1. Headline metrics** (`all.5way.md`, `all.r12.overlay.md`, `all.r11.overlay.md`; D-step bins from the same files, computed by
kit `pd/decode_steps_b20.py` as running x accept / gen_tput from D `Decode batch` lines; not a kernel timer):

| arm | what | tok/s/GPU | TPOT p50 | step 1-20 | step 21-40 |
|---|---|---|---|---|---|
| nax10 | native, no AKLR | 189,254 | 9.94 | 22.86 | 34.06 |
| alf6 | AKLR, our PR contracts disabled | 192,914 | 9.00 | 21.47 | 31.36 |
| alm6 | AKLR main 13fecdce only | 191,489 | 9.10 | 21.50 | 31.38 |
| aln6 | AKLR on, 5 PRs (merge 648f7597) | 193,783 | 8.71 | 20.80 | 30.30 |
| alk11 | overlay smla/mhc/gemm (overlay6_0523_notopk) | 198,194 | 8.03 | 21.56 | 28.00 |
| alk12 | overlay 5-op + topk, flydsl 0.4.2 (overlay6_0523_idx) | 198,910 | 8.05 | 21.41 | 28.17 |

**E2. Mix-standardized step.** Reproduce: stream the D `Decode batch` lines and the client `Phase profiling (profiling) started`
line of each run, then keep lines inside [start, start+1200 s] (same rule as `decode_steps_b20.py`). For every #running-req
value n with >= 5 lines in every run, take the median step per n. Weight it by the pooled line count of the 6 v3-158 runs.
n = 21, 22 are excluded in 21-40 and n = 1, 17-20 in 1-20 (< 5 lines in some run).
The input was streamed to `/dev/shm/yihou_decode_lines.txt` (9.2 MB, sha256 8471366...) and `/dev/shm/yihou_decode_lines2.txt`
(5.9 MB, sha256 9ddc27b...). These are temp files, not kept; regenerate with:
`spur_remote.sh 'R=/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs; for r in nax10 alf6 aln6 alm6 alk11 alk12 aln5 alf3 aln3 alm3; do grep -h "Phase profiling (profiling) started" $R/s16-$r-2p1d4-stickyp2-mr1024-m085d084-c320/bench/client.log | head -1 | sed "s/^/#HDR $r /"; grep "Decode batch" $R/s16-$r-2p1d4-stickyp2-mr1024-m085d084/d0/server.log | sed "s/^/$r /"; done'`.

| run | mean running in 21-40 | std 1-20 | std 21-40 | std 21-28 | std 29-40 |
|---|---|---|---|---|---|
| nax10 | 31.52 | 22.09 | 32.62 | 30.53 | 34.34 |
| alf6 | 29.85 | 20.89 | 31.30 | 29.36 | 32.89 |
| alm6 | 29.92 | 20.94 | 31.31 | 29.32 | 32.95 |
| aln6 | 29.23 | 20.57 | 30.64 | 28.58 | 32.32 |
| alk11 | 27.63 | 21.01 | 29.04 | 27.56 | 30.26 |
| alk12 | 27.81 | 20.95 | 29.14 | 27.59 | 30.41 |
| aln5 (v3-158, AKLR on, old heads c5d8d2ae, no #515) | - | 21.37 | 31.47 | 29.38 | 33.17 |
| alf3 / aln3 / alm3 (v3-221, AKLR 43c6b8b4 era, no #515) | - | 21.83 / 21.47 / 21.75 | 32.27 / 31.58 / 32.23 | 30.16 / 29.51 / 30.22 | 34.00 / 33.28 / 33.89 |

Raw sub-bin medians (no standardization), aln6 vs alk12: running 21-28 28.52 vs 27.47 (n 1253 vs 1904 lines), 29-32 31.10 vs
29.03 (959 vs 755), 33-40 34.23 vs 32.28 (533 vs 351), 11-20 21.46 vs 22.08, 1-7 17.11 vs 16.23.

**E3. AKLR smla served rows** (aln6 D `server.log`, `[aklr op] contract=dsv4_sparse_decode@1.0`, pid 30771 = one rank; the other
ranks are the same per `all.r6.off-on.md`: 40 served = 10 x 4 ranks): served at n_tokens 48, 72, 84, 96, 108, 120, 132, 144,
156, 168. `not_qualified` at 6-42 and 60. `inaccurate` at 180, 192, 240. `no_workload` at >= 264 and at the second schema
variant (extra_page_size 256). Overlay kfov hit keys (`all.r12.overlay.md`): `smla_n6`..`smla_n168` and `smla_gen_n180/192/240`
(912 each), with fallbacks only for untuned rows >= 264 (B44+), `smla_orig_big` and `swa_only`. Caveat: kfov counters count
graph-capture forwards, not replays (mission 10:40Z). 1.42% of alk12 decode lines are at B > 40 (mission 10:40Z).

**E4. What is in the AKLR arms but not in native/overlay** (code read, `/var/tmp/yihou/aklr_node/merge_wt_20261205-045150`,
`aklr/plugins/sglang/speculative/dsv41_glue.py`). On DeepSeek-V4.1-Flash model init AKLR:
- sets 6 SGLang knobs with setdefault (`SGLANG_OPT_DSV41_DSPARK_POST_FOLD`, `_PREPARE_INPUTS_ONCE`, `_MID_FOLD`,
  `_ONE_LAUNCH_COMMIT_STAGE`, `SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH`, `_SKIP_PREFILLED_INPUTS`; off switch
  `AKLR_SGLANG_DSV41_DSPARK_FOLDS=0`);
- sets `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE=1` (#515 b2bea5af; off switch `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0`);
- installs the DSpark step glue (#469 92bc1f10; off switch `AKLR_SGLANG_DSV41_GLUE=0`).

The D logs show `aklr installs DeepSeek-V4.1's DSpark step glue` 4x in alf3/aln3/alf6/aln6/alm6 and 0x in nax10/alk12.
`#515`'s wo_a route served 0 points (deepseek_v4_wo_a_mxfp8 204 no_workload in both alf6 and aln6, `all.r6.off-on.md`).
AKLR-main hc_boundary (140 points) and hc_boundary_post (140 off / 56 on) are served in the off arm too.
Ancestry: #515 is in 13fecdce (r6 main and merge 648f7597). It is NOT in c5d8d2ae (aln5, aln3) or 43c6b8b4 (r3).
aln5 served Forge `mxfp8_linear_n1792_k5120` (272 points, `all.r5.on.md`). aln6 served 0 and had 0 fallback
(OUT_OF_CONTRACT on preshuffled weights, mission 07:44Z).

**E5. AKLR per-contract serving, aln6** (`all.r6.off-on.md`): mhc boundary_norm 84 served (all rows 6-240), indexer plain/source/
reindex 68 each (rows 12-240), smla 40 (E3), fused_moe 8 (n_tokens 24 and 528 only; 76 not_qualified), mxfp8_linear 0.

**E6. Per-op kernel speedups (each vs its own baseline, not comparable 1:1).**
- Forge r3 final, cumulative vs incumbent, bin S/M (mission 20:03Z, 12-04): mHC 3391e7d 2.043/2.031, smla 5385992 1.522/1.652,
  indexer 7a52496 1.341/1.407, GEMM 02f7f9d 1.169/1.182, MoE 43cfc93 1.152/1.147.
- AKLR validate rid 6 (`/shared_nfs/yihou/aklr_node_20261204/results/crsuse2-m2m-v3-158/validate/all.pr.20261205-045223/validation-report.log`):
  hc_boundary_norm 1.81-2.21; sparse_decode 1.11-1.51 (accuracy 8/11) and 0.86-1.24; mxfp8_linear 0.91-1.75 per shape;
  fused_moe 0.97-1.13; indexer plain 1.67-8.80, source 3.62-6.79, reindex 1.23-1.48.
- Overlay heads in alk12 (kfov state): mhc 3391e7d, indexer 7a52496, smla 5385992, gemm 02f7f9d, topk aiter main.
- Op time shares for scale (nightly image, not 0.5.23; packup_20261204 `parts/1_measure/results/HOT_OPS.md`, tool3 B32/L128k):
  dense FP8 GEMM 4.43 ms, smla 2.69, mHC 2.09, indexer 0.48+0.21, MoE 11.82, collectives 5.67, step 33.33 ms.
  Forge GEMM at 1.18x on 4.43 ms is about 0.68 ms. Forge smla at 1.65x on 2.69 ms is about 1.06 ms. Both are arithmetic estimates.
- Earlier LOO (nightly image, round-2 kernels, tool3 B32; packup_20261204 `parts/5_overlay5_ab/README.md`): ms saved mhc 0.734,
  smla 0.708, gemm 0.561, indexer 0.222, moe 0.189, topk 0.124 (non-additive). The e2e overlay gain (A = 3.48 ms) is larger
  than these tool3 numbers. The serving > tool3 gap was already open (packup_20261204 part 6 notes N4); cause unknown.

**E7. Graphs.** HOT_OPS.md section 0: the decode step is in CUDA graphs and eager work is about 0.4-1 ms per step. AKLR route
selection happens in Python at the call. Under graph replay that call does not re-run (code-level reasoning, not measured
for AKLR).

**E8. Noise pairs** (E2): alf6 vs alm6 31.30 vs 31.31. aln3 (v3-221) vs aln5 (v3-158), same head c5d8d2ae: 31.58 vs 31.47.
alk11 vs alk12: 29.04 vs 29.14. Raw TPOT: aln3 9.20 vs aln5 9.19 (mission 05:16Z).

## 4. Unknowns (each with the measurement that answers it)
- **GEMM: Forge GEMM vs aiter preshuffled.** Unknown which is faster at our shapes. Measure: aiter preshuffled GEMM vs Forge
  02f7f9d per shape (AKLR validate with a preshuffled baseline, or tool2). E2e: AKLR on with `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0`.
- **Split of term B** (glue/folds vs preshuffle vs main hc). Measure: AKLR off arms with each switch at 0 (one at a time), or
  native + `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE=1` alone.
- **The 0.99 ms at running 21-28.** Measure: per-kernel D trace (calib profiler) of aln6 vs alk12 at the same bucket, and overlay
  LOO on 0.5.23 (-gemm, -smla, -mhc).
- **Why AKLR smla is `inaccurate` at 180/192/240 and `not_qualified` at <= 60.** The validate log shows accuracy 8/11 on the smla
  schemas. Which rows fail was not read here (validation-report/report.md).
- **Why the AKLR arms are faster in bin 1-20** (20.57 vs 20.95 std). Term B (1.20 ms) exceeds the overlay's gain there (1.14 ms).
  Which part of B: unknown (same experiments as term B).
- **Run-to-run noise distribution.** All numbers are single runs. Two or three repeats per arm would bound it.

## 5. Next experiments (ranked by expected information per GPU hour)
1. AKLR on with `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0` (our GEMM PR then serves) on the same node as an aln/alk pair. This
   isolates the GEMM term and shows whether AKLR on + Forge GEMM closes the gap.
2. Overlay + AKLR-main infra: overlay arm with the 6 DSpark fold knobs set (and the preshuffle knob with the GEMM op off). This
   shows whether term B adds on top of the overlay. If additive, the best stack is about 29.1 - 1.3 ms.
3. Per-op `AKLR_DISABLE` arms (smla, mhc) and overlay LOO (-smla, -mhc, -gemm) on 0.5.23 for per-op e2e attribution.
4. Fix the AKLR smla coverage: accuracy at rows 180/192/240 and qualification at <= 60. Expected about 0.5 ms (estimate, E3).
5. Repeat aln6 and alk12 once each for a noise bound.

## Verifier corrections (adversarial check, 2026-12-05; supersede the claims above where they conflict)
- The "~0.5 ms smla coverage" attribution is NOT supported: alf6 (no AKLR smla at any row) vs alk12 also widens by 0.71 ms from
  running 21-28 to 29-40, so the larger gap at larger B does not identify smla. Differencing aln6-alf6 across sub-bins gives ~0.2 ms in
  the sub-bin, ~0.1 ms over bin 21-40. smla coverage share: unknown, likely small.
- The "-0.8..-1.0 ms from preshuffle" statement is NOT isolated: aln5->aln6 also turned on AKLR smla/indexer serving and dropped Forge
  GEMM; alf3->alf6 is cross-node and spans AKLR main 43c6b8b4->13fecdce. Preshuffle effect: unknown until an arm runs with
  AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0.
- Noise: alk11/alk12 is not a near-identical pair (it differs by indexer+topk+flydsl). Only 2 valid pairs (alf6/alm6, aln3/aln5) in bin
  21-40, both ~0.1 ms; no noise distribution exists.
- Exact decomposition A-B-C (3.48-1.32-0.66 = 1.50 ms, bin 21-40 normalized) and the 0.63 ms batch-composition term stand as computed.
