# Indexer and router top-k: how the A/B tests went, and what each contributes by itself

Question (user, 2026-12-05): how did the indexer and top-k A/B tests go, and roughly how much does each contribute to
decode performance by itself? Written 2026-12-05 from files only (no new runs). Paths abbreviated:
`WS=/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202`,
`P05=$WS/dsv41_decode_kf_20261202.packup_20261205/parts`, `P04=$WS/dsv41_decode_kf_20261202.packup_20261204/parts`,
`V158=$P05/12_forge_overlay_e2e_0523/results/nfs_v3158/crsuse2-m2m-v3-158`,
`NR=$P05/13_aklr_closing/results/nfs_results/results`.
"top-k" below = the MoE ROUTER top-k (aiter `topk_gating`, 384 experts, top-6), replaced by aiter main 826369e9a's
`topk_gating_kernel_opt_vwave`. The indexer's own top-512 selection is part of the indexer op (Forge workset replays the
whole logits -> candidate blocks -> top-k transform chain).

## 1. Answer

- **Each op by itself is ~0.4-0.7 % of the in-process decode step; together ~1 %.** The only isolated measurement of
  either op is the tool3 leave-one-out (LOO) at B32/rank, L=128k on the v1.0 nightly image (single runs, 2026-12-04):
  removing the indexer (Forge r2 607d64c) costs 0.222 ms (0.67 % of the 33.373 ms baseline step), removing the router
  top-k costs 0.124 ms (0.37 %). Every other op saved more: mhc 0.734, smla 0.708, gemm 0.561 ms; MoE 0.189 ms.
- **The calib profile share times (1 - 1/speedup) predicts the same size.** At B32 L128k the indexer kernels are 0.69 ms
  of a 32.86 ms step (2.1 %). With the r3 speedup 1.407x (bin M) that gives about 0.20 ms (0.6 %); with the r2 1.316x it
  gives 0.17 ms, against 0.222 ms measured by LOO. Router top-k is 0.32 ms (1.0 %), flat in L. The kernel profile measured
  317 -> 203 us/step (0.113 ms saved), against 0.124 ms measured by LOO.
- **The indexer is the only one of the two that grows with context.** Its share goes from 1.4 % (B32 L32k) to 3.4 %
  (B32 L300k), so the expected saving goes from about 0.13 to 0.33 ms per step at B32 (r3 speedup).
- **The e2e c320 test did not isolate either op.** alk12 (5-op: +indexer +top-k, with flydsl 0.4.2 mounted) vs alk11
  (3-op smla/mhc/gemm) on v3-158, single runs: tok/s/GPU 198,910 vs 198,194 (+0.36 %), TPOT p50 8.05 vs 8.03 ms, TPOT p90
  9.39 vs 9.65 ms, D step median running 1-20 21.41 vs 21.56 ms (-0.7 %), 21-40 28.17 vs 28.00 ms (+0.6 %). The two bins
  move in opposite directions. The expected effect is about -1 % of the step (section 4). The pair is confounded by
  flydsl 0.4.2 being on sys.path only in alk12. The planned clean pair alk7 (idx-off) / alk8 (idx-on), with flydsl 0.4.2
  in both arms, was **not run**: alk7's D engine died at startup (08:45:50Z, the `_ov_topk.py` 9-arg fallback bug), and
  node time then ran out. alk8 was never launched.
- **e2e single runs probably cannot resolve a ~1 % step effect.** The only clean cross-node repeat (AKLR-on with the
  same heads, aln3 on v3-221 vs aln5 on v3-158) agrees within 0.2 % on step medians. The alk11/alk12 bin deltas
  (+/-0.6-0.7 %, opposite signs) are already the same size as the expected combined effect. Section 5 has the
  resolution argument and section 7 the experiments that would pin each op.

## 2. Table: every first-hand measurement found

| # | what | indexer | router top-k | source |
|---|---|---|---|---|
| a1 | Forge r1 per-op, cumulative vs v1.0 incumbent, bin S / bin M | 894edf9 1.146x / 1.201x | - | `$WS/forge/RESULT.md` l.110 (remeasure_final/FINAL.log) |
| a2 | Forge r2 per-op | 607d64c 1.224x / 1.316x | - | `$WS/forge/RESULT.md` l.170 |
| a3 | Forge r3 per-op (min case) | 7a52496 1.341x (1.109) / 1.407x (1.184); +9.6 % / +6.9 % vs r2 | - | `$WS/forge/RESULT.md` l.225; mission.md 20:03Z |
| a4 | top-k kernel profile, B32 L128k, arm A (image 581579ab) vs arm C (aiter main) | - | 316.8 -> 203.4 us/step (kernel 303.8 -> 190.2 us, 40 calls: 7.6 -> 4.8 us/call); 1.56x | `$WS/forge/final_r2_20261203/t3_abc_20261203/r2_profile_redo/kernels_{A,C}.txt`; RESULT.md l.186 |
| a5 | top-k eager smoke, v1.0 image vs main build (us/call, timed from Python) | - | R 648-960: 11.74-12.09 vs 9.44-9.74 us (1.23-1.25x) [14 rows in log]; team-polls: "104 row counts, 11.6-12.1 -> 9.4-9.7 us/call" | `$P04/5_overlay5_ab/results/node_logs/n182_topk_smoke.out`; `$WS/coordination/team-polls.md` 02:35:57Z |
| a6 | top-k eager smoke, 0.5.23 image vs main build (gate_idx5) | - | 104 rows R 5..960: image median 11.95, main 10.27 us; ratio 1.131-1.190 (median 1.163); R=6 11.60 vs 9.99; R=10 11.75 vs 10.15; R<=240 median saving 1.65 us/call | `$V158/gate_idx5/a_topk_build.log` |
| b1 | tool3 r5 A vs X (all 6 ops, r2 heads), v1.0 image, L128k | (in X) | (in X) | B8 21.245 -> 19.613 (-7.68 %), B32 33.373 -> 31.475 (-5.69 %), B40 37.251 -> 35.318 (-5.19 %) - `$P04/5_overlay5_ab/results/r5_summary.md` |
| b2 | tool3 LOO at B32 L128k (single runs; saved = LOO - X) | X-indexer 31.697 ms: **0.222 ms (0.67 %)** | X-topk 31.599 ms: **0.124 ms (0.37 %)** | `$P04/5_overlay5_ab/results/r5_ab_loo.csv`, `r5_summary.md` |
| b3 | tool3 r1/r2 A/B (3 ops, indexer and top-k NOT integrated) | not in arm | not in arm | RESULT.md l.122-133, 172-181 |
| b4 | tool3 r3 A/B with r3 heads | not run (`kit_r3/round3/r3_t3ab.sh` ready; openai node never ran it) | same | RESULT.md l.231-232; mission.md 10:38Z |
| c1 | e2e c320, 0.5.23 image, alk11 (3-op) vs alk12 (5-op +indexer 7a52496 +top-k main +flydsl 0.4.2), single runs | see section 4 | see section 4 | `$V158/pd/all.r11.overlay.md`, `$V158/pd/all.r12.overlay.md` |
| c2 | e2e clean pair alk7 idx-off / alk8 idx-on | NOT RUN (alk7 D died at startup 08:45:50Z, rc=4; alk8 never launched) | - | `$V158/pd/go_alk7.log`; `$V158/after_alk9.log` l.66-68 |
| c3 | e2e c320 v1.0 image, X2 (overlay5q, all 6 ops) vs A native | in X2, not separable | in X2, not separable | RESULT.md l.199-210 (step -9.1 % 1-20, -11.1 % 21-40) |
| c4 | AKLR PR arm (0.5.23) on vs main: indexer plain/source/reindex 68 points served | mixed with mhc/smla/moe, not separable | top-k not in AKLR (#514 "r3 top-k not portable") | mission.md ~07:45Z (r6), 04:16Z |
| d1 | calib profile shares | see section 3 | see section 3 | `$P04/1_measure/results/t3_grid_families.md`; r2_profile_redo/kernels_A.txt |

Forge bins: S = B/rank 1-20 (verify rows 6-120), M = B/rank 21-40 (rows 132-240)
(`$P04/3_forge_r1/spec/PLAN.md.copy` l.16; `WORKSET_TEMPLATE.v2.md` l.44-45). The Forge cumulative numbers are against
the ORIGINAL v1.0 nightly incumbent, not against the 0.5.23 image's kernels.

## 3. Time share in the decode step (calib profile, tool3, v1.0 image)

GPU kernel ms per DSPARK iteration, mean of 4 ranks, 5 profiled iterations, synthetic prefix tail 2048
(`$P04/1_measure/results/t3_grid_families.md`). Indexer = `indexer_logits_q` + `indexer_topk_select`.

| B/rank, L | indexer logits | indexer top-k select | **indexer total (share)** | **router top-k (share)** | TOTAL busy |
|---|---|---|---|---|---|
| B8, 32k | 0.18 | 0.13 | 0.31 (1.5 %) | 0.33 (1.6 %) | 21.04 |
| B8, 128k | 0.23 | 0.17 | 0.40 (1.9 %) | 0.33 (1.6 %) | 20.96 |
| B8, 300k | 0.31 | 0.21 | 0.52 (2.4 %) | 0.34 (1.6 %) | 21.39 |
| B32, 32k | 0.30 | 0.14 | 0.44 (1.4 %) | 0.31 (1.0 %) | 32.43 |
| B32, 128k | 0.48 | 0.21 | 0.69 (2.1 %) | 0.32 (1.0 %) | 32.86 |
| B32, 300k | 0.78 | 0.37 | 1.15 (3.4 %) | 0.32 (1.0 %) | 33.47 |
| B40, 300k | 0.98 | 0.42 | 1.40 (3.8 %) | 0.33 (0.9 %) | 37.27 |

The r2 profile redo at B32 L128k gives the same split: indexer_logits_q 477.6 + indexer_topk_select 211.7 us/step,
moe_router_topk 316.8 us/step, total 32430.8 us/step (`r2_profile_redo/kernels_A.txt` l.1, 14-17). The router top-k is
40 calls/step (verify layers). The indexer runs in the target verify forward only (8 layers; the DSPARK draft has no
indexer; `$WS/forge/ab_overlay5/_ov_indexer.py` docstring). The context L seen by serving c320 AgentX D ranks was not
measured here (unknown; see section 6).

## 4. Expected vs measured contribution

Expected saving = share x (1 - 1/speedup). Indexer speedup from Forge per-op (bin S for B8, bin M for B32), assumed
uniform over L. This is an assumption: the per-L split of the Forge cases was not read. Router top-k uses two speedups:
the kernel profile's 1.56x (B32 only) and the eager smoke's 1.16x (0.5.23), which bracket it.

| op | point | share ms | speedup | expected saved ms (% of step) | measured |
|---|---|---|---|---|---|
| indexer r2 607d64c | B32 L128k | 0.69 | 1.316 | 0.166 (0.50 %) | LOO **0.222 ms (0.67 %)**, single run |
| indexer r3 7a52496 | B8 L32k / 128k / 300k | 0.31 / 0.40 / 0.52 | 1.341 | 0.079 / 0.102 / 0.132 (0.38 / 0.49 / 0.62 %) | none |
| indexer r3 7a52496 | B32 L32k / 128k / 300k | 0.44 / 0.69 / 1.15 | 1.407 | 0.127 / 0.200 / 0.333 (0.39 / 0.61 / 0.99 %) | none |
| router top-k (main vwave) | B32 L128k | 0.317 | 1.56 (profile) | 0.113 (0.34 %), equal to the profile delta | LOO **0.124 ms (0.37 %)**, single run |
| router top-k (main vwave) | B32, eager smoke ratio | 0.32 | 1.16 | 0.044 (0.13 %) | (smoke times include Python launch overhead; the profile is the kernel-time number) |
| router top-k | B8 | 0.33 | 1.56 / 1.16 | 0.12 / 0.05 (0.6 / 0.2 %) | none |
| **both (r3 idx + top-k)** | B32 L128k | 1.01 | - | **~0.31 ms (~0.95 %)** | LOO sum (r2 idx) 0.346 ms (1.04 %); LOO savings over all 6 ops are not additive (sum 2.538 > total 1.898 ms) |

e2e (v3-158, 0.5.23 image, c320, single runs; D step median by running, from `$V158/pd/all.r1{1,2}.overlay.md` l.19-22):

| run | ops | tok/s/GPU | TPOT p50 / p90 ms | step 1-20 (n) | step 21-40 (n) | step 41-64 (n) | accept |
|---|---|---|---|---|---|---|---|
| alk11 | smla mhc gemm | 198,193.93 | 8.03 / 9.65 | 21.56 (1460) | 28.00 (2990) | 38.86 (90) | 3.510 |
| alk12 | + indexer 7a52496 + top-k main + flydsl 0.4.2 | 198,909.99 | 8.05 / 9.39 | 21.41 (1490) | 28.17 (3010) | 39.17 (67) | 3.514 |
| delta | | +0.36 % | +0.2 % / -2.7 % | -0.7 % | +0.6 % | +0.8 % | |

Expected for alk12 vs alk11 (if serving L is near 128k): about -0.2 ms in bin 1-20 (-1.0 % of 21.5 ms) and about
-0.3 ms in bin 21-40 (-1.1 % of 28 ms). Measured: -0.15 ms and +0.17 ms. This is consistent with "no resolvable change",
not with "the two ops do nothing". Serving proof: alk12 D ranks hit idx_plain 1683, idx_page8 612, idx_source 153,
topk 11760, topk_orig_e128 450, and no idx_orig_* keys (`all.r12.overlay.md` l.74-77). The counters count eager/capture
calls, not graph replays. alk11 compat list has no flydsl 0.4.2 entry; alk12 loads `flydsl 0.4.2 from
/kfov6_flydsl/flydsl/__init__.py` in every D rank (`all.r11.overlay.md` l.67; `all.r12.overlay.md` l.67-79).

Confounders in alk11 vs alk12, all unmeasured:
1. flydsl 0.4.2 replaces the image's flydsl 0.4.0 in alk12 only. Which other D kernels it changed was not measured.
2. The baseline differs. On the 0.5.23 image the overlay replaces the image's indexer chain with the v1.0 + Forge stack
   (vendored 1.0 top-k; forge2: topk_v2.cuh differs ~700 lines, mission.md 04:47Z/04:49Z). The alk12 delta is
   therefore "Forge stack vs 0.5.23 native", not "Forge vs v1.0 incumbent" (the a1-a3 numbers). On 0.5.23 the router
   call path is `biased_topk_jit_kernel_impl` (`$V158/gate_idx5/d_smoke_topk_path.log`).
3. The running mix differs slightly (n per bin above) and there is one run per arm.

## 5. Can e2e resolve it? (noise)

- e2e repeats found (c320, 0.5.23 image, same config):
  - aln3 (v3-221) vs aln5 (v3-158), AKLR on with the old PR heads. tok/s 191,585 vs 192,035 (+0.23 %); TPOT p50
    9.20 vs 9.19; step 1-20 21.98 vs 21.99; step 21-40 31.92 vs 31.87 (-0.16 %).
    Sources: `$NR/crsuse2-m2m-v3-221/pd/all.r3.off-on.md` l.24-27; `$V158/pd/all.r5.on.md` l.6-22. That aln5 used
    the same heads as aln3 rests on mission.md 05:16:53Z ("old heads"); not re-verified by checksum.
  - alf3 vs alf6 (AKLR off) and alm3 vs alm6 (AKLR main) differ by +2.4 % tok/s and -5..-7 % step, and by +0.6 % tok/s
    and -5 % TPOT respectively (`$NR/crsuse2-m2m-v3-221/pd/all.r3.*`, `$V158/pd/all.r6.3way.md`). These are NOT
    clean repeats: the AKLR checkout changed between r3 and r6 (#515 preshuffle default; whether r3's off arm had it is
    unknown). They are not used as noise.
- In-process noise: tool3 B32 A over 4 runs spans 0.122 ms (0.37 %); X 2 runs 31.474 / 31.476
  (`$P04/5_overlay5_ab/results/r5_summary.md`).
- Reading: a single clean e2e pair agreed within ~0.2 %, but one pair is not a noise distribution. The alk11/alk12
  bin deltas (+/-0.6-0.7 %, opposite signs) are as large as the expected combined effect (~1 %), and each op alone is
  ~0.4-0.6 %. With one run per arm, e2e cannot attribute a per-op effect of this size. tool3 LOO, whose noise is
  ~0.4 % of the step from 4 repeats, can resolve 0.12-0.22 ms only marginally with single runs. It needs >= 3 repeats
  per arm (see section 7).

## 6. Unknowns (and the measurement that would answer each)

- Indexer r3 (7a52496) in-process saving: never measured; LOO used r2 607d64c. -> tool3 LOO with the r3 pack (7a).
- Router top-k and indexer contributions on the 0.5.23 image: no in-process run on that image. -> tool3 on 0.5.23 (7b).
- Effect of flydsl 0.4.2 alone on the D step: never measured. -> the alk7/alk8 pair with flydsl in both arms (7c), or
  tool3 X vs X+flydsl0.4.2.
- Serving context L distribution at c320 on D (it sets the indexer share, 1.4-3.4 % at B32): not measured here. -> read
  per-request prompt+generated lengths at D from the alk12 D server.log / bench client output, or log seq_lens in the
  overlay.
- Why LOO savings are not additive (sum 2.538 > total 1.898 ms): not measured.
- Why the router top-k is 1.56x in the kernel profile but 1.16-1.25x in the eager smoke: the smoke timing method
  (us/call from Python) was not inspected. -> rocprof both kernels at R = 6B, B in {8, 32, 40}.
- Per-L split of the Forge indexer speedup inside each B bin: not read from FINAL.log. -> read the per-case rows of
  forge_status_r3/remeasure_final/FINAL.log for dsv41_indexer_decode.
- Indexer/top-k contribution under AKLR: AKLR serves the indexer (68 points each route), but no AKLR arm isolates it.
  -> AKLR on with `AKLR_DISABLE=dsv4_indexer_*` vs on.

## 7. Next experiments (exact)

a. **tool3 LOO, r3 heads, v1.0 image (in-process, cheapest, best resolution).** `forge/kit_r3/round3/r3_t3ab.sh` (or
   `r3_t3ab_oai.sh`) with PACK=forge_status_r3/final_r3_20261204. Add arms X-indexer and X-topk to its step-6 sequence
   at B8 / B32 / B40 and L 32k / 128k / 300k, >= 3 interleaved repeats per arm (current sequence has only A/X). Expected
   effect at B32 L128k: indexer ~0.20 ms, top-k ~0.11 ms, against ~0.12 ms (0.37 %) A spread.
b. **Same LOO on the 0.5.23 image** (ab_overlay6, KFOV_COMPAT=0523, overlay6_0523_idx), both arms with flydsl 0.4.2.
   This is the image the KPI may use.
c. **e2e clean pair alk7/alk8** on one node, back to back, c320 AgentX, same kit (`kit_20261205-085319`, go_cru_aklr.sh
   arm=overlay). alk7 = OVL_DIR overlay6_0523_idxoff, alk8 = overlay6_0523_idx (both carry flydsl 0.4.2; only the
   indexer differs), `_ov_topk.py` md5 65510dac in both, gate step (d) GATE_PASS first. Run it as an ABBA order
   (alk7, alk8, alk8, alk7) so drift and order can be seen; one pair alone is below the expected ~0.6 % per-op effect at
   this noise level. A separate top-k pair would be idx-on with KFOV_OPS without/with topk.

## Sources read

`$WS/mission.md` (l.218-256); `$WS/forge/RESULT.md`; `$P04/5_overlay5_ab/{README.md,results/r5_summary.md,
results/r5_ab_loo.csv,results/node_logs/n182_topk_smoke.out}`; `$P04/1_measure/results/{t3_grid_families.md,
t3_grid_steptime.md}`; `$P04/3_forge_r1/spec/{PLAN.md.copy,WORKSET_TEMPLATE.v2.md}`;
`$WS/forge/final_r2_20261203/t3_abc_20261203/r2_profile_redo/kernels_{A,C}.txt`; `$WS/forge/ab_overlay5/
{_ov_indexer.py,HITS_EXPECTED.md,BUILD_NOTE_topk.md}`; `$V158/pd/{all.r11.overlay.md,all.r12.overlay.md,all.r5.on.md,
all.r6.3way.md,native.r10.native.md,all.5way.md,go_alk7.log}`; `$V158/gate_idx5/{a_topk_build.log,c_smoke_idx.log,
d_smoke_topk_path.log}`; `$V158/after_alk9.log`; `$NR/crsuse2-m2m-v3-221/pd/all.r3.{off-on,main}.md`;
`$WS/coordination/team-polls.md`; `$WS/forge/kit_r3/round3/r3_t3ab.sh`.

## Verifier corrections (2026-12-05)
- "Every other op saved more" is wrong for the indexer: MoE LOO saved 0.189 ms < indexer 0.222 ms. It holds only for top-k.
- aln3 vs aln5 agree within ~0.2% only in bins 1-20 and 21-40; overall step median differs 0.36%, bin 41-64 0.43%, TPOT p90 1.8%.
  Same-heads for that pair rests on mission.md text only (no checksum).
