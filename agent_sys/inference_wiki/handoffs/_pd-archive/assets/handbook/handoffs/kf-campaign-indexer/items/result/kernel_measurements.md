# DSA indexer (logits + top-2048) — every kernel-level measurement of the KF candidate, by source

All times are per call, CUDA-graph replay, MI355X (gfx950), GLM-5.2-MXFP4 decode TARGET_VERIFY shapes
(rows = 6 x bs, 32 index heads x 128, fp8 index-K cache, page 64, top-k 2048). Evidence class: experiment
(first-hand records); "derived" = arithmetic on those records done while writing this handoff.

## 1. Pristine task baseline (task VALIDATION, v0.5.21 image, 2026-10-20, two runs)

| case | run A ms | run B ms | status |
|---|---|---|---|
| T48_bs8 | 0.376482 | 0.377443 | unscored |
| T60_bs10 | 0.364913 | 0.365972 | scored |
| T72_bs12 | 0.488164 | 0.487903 | scored |
| T84_bs14 | 0.471003 | 0.470923 | unscored |
| median_ms (P-weighted) | 0.432564 | 0.432900 | spread 0.08 % |

Breakdown (same pools): bs10 logits 274 us + top-k 86 us; bs12 logits 308 us + top-k 174 us.
Uniform-context anchors vs in-model profile: 272 / 342 / 340 / 338 us vs 280 / 337 / 334 / 340 us (bs 8/10/12/14).
Heterogeneous workset contexts (bs12 mean 181 K, max 433 K) cost more: bs12 logits 308 vs 246 us, top-k 174 vs 87 us
(top-k doubling mechanism not established).

## 2. KF campaign best (iter 15, commit c2cacf5f, KF benchmark.json, three measurements)

| case | pristine (KF re-measured) ms | iter 15 ms | speedup (derived) |
|---|---|---|---|
| T48_bs8 (unscored) | 0.376974 | 0.135592 | 2.78x |
| T60_bs10 | 0.363464 | 0.134001 | 2.71x |
| T72_bs12 | 0.487415 | 0.134852 | 3.61x |
| T84_bs14 (unscored) | 0.471005 | 0.137742 | 3.42x |

KF score: measurement mean-case speedups 3.170 / 3.177 / 3.153 -> reported 3.153284 (the minimum).
KF raw-mean diagnostic: 0.4665 -> 0.1352 ms (its definition is not the simple mean of the case table above; not
re-derived). Validation: "Full suite: PASS SNR=100.0dB" (100 dB = every row's top-k scores equal to the reference).
Note the candidate is flat ~0.134-0.138 ms across bs 8-14, while pristine grows with the longest row.

## 3. In the e2e image (kbench, v0.5.22-based stack, 2026-10-23, overlay FORCE_ORIG in one process)

| case | prod ms | KF ms | speedup | correctness |
|---|---|---|---|---|
| T48_bs8 | 0.3777 | 0.1339 | 2.820x | identical top-k sets 48/48 rows |
| T60_bs10 | 0.3624 | 0.1308 | 2.770x | 60/60 |
| T72_bs12 | 0.4896 | 0.1340 | 3.654x | 72/72 |
| T84_bs14 | 0.4688 | 0.1357 | 3.455x | 84/84 |

CHECK line at rows 48: logits `maxabs=7.629e-06 exact=False` (fp32 summation order), top-k sets 48/48 identical.
kbench calls `aiter_paged_mqa_logits` directly, so it times rows 48 on the KF path; in the server, rows <= 48 never
reach this path (section 5).

## 4. Logits and top-k separately vs newer upstream (2026-10-29, v0.5.22 image + aiter main 6fe1bfc pa_mqa_logits)

| rows | logits: aiter main / KF (us) | top-k: v1 / v2 (sglang default) / KF (us) |
|---|---|---|
| 48 | 277 / 95 | 91 / 56 / 47 |
| 60 | 273 / 95 | 92 / 48 / 48 |
| 72 | 311 / 96 | 184 / 96 / 48 |
| 84 | 290 / 96 | 179 / 90 / 48 |

KF logits are not bitwise equal to aiter (max |diff| 7.6e-6); top-k sets equal. KF top-k beats the default v2
only at >= 72 rows (2x); at 48 / 60 rows it is level with v2.

## 5. Where it engaged in serving (DPA decode, AgentX C56, decode log of KF-on round kfb2)

| rows (TARGET_VERIFY) | decision logged |
|---|---|
| 6..48 | orig only: these logged calls reached the wrapper and were declined by the gate (mode not recorded; most likely non-TARGET_VERIFY, e.g. DRAFT_EXTEND). TARGET_VERIFY calls with <= 48 rows go to the gfx950 fused decode indexer (MAX_ROWS = 48, code read) and never reach the wrapper |
| 60, 72, 84, 96, 108, 120 | both `-> KF` and `-> orig` lines (4 each; the log is de-duplicated per decision and row count, so which calls went to orig — another forward mode or another gate term — is not separated) |
| 132, 144 | orig (> 128-row cap) |

Per-rank decode batch in the profiled windows: kfa1 (KF off) mean 5.38, bs <= 8 in 88.3 %, bs 9-18 in 11.6 %;
kfb2 (KF on) mean 4.60, bs <= 8 in 92.9 %, bs 9-18 in 7.1 %. The campaign tuned bs 8-14 (workset batch model
N(9, 5/3), P = 2.0 / 42.3 / 48.7 / 6.9 % for bs 8/10/12/14).
