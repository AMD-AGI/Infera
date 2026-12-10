# Part 25: smla MX_QK provenance/activation audit + phase 0 eager check + rid 18 launch (2026-12-10)

## Purpose
User 2026-12-10:
(1) The smla fix must be lossless. Is the alk16 "fix" a regression, or was it never activated?
(2) Where is the remaining AKLR-on vs overlay gap?

## 1. Audit (CPU, read-only)
Workflow wf_390b7e10-c3a: 3 investigators and 1 adversarial verifier. Output: `results/audit_20261210/`, `AUDIT.md` first.

**Which runs ran the broken kernel.** Kernel sha256 hashes plus kfov hit counters plus D-log pool sizes show:
- Every 0.5.23 overlay gain ran the broken MX_QK smla: alk11/alk12 (TPOT ~-19% vs native nax10), alk14, gk15.
- So did the forced-smla AKLR arms (afs13/afo13/gs15). It is unverifiable whether those arms executed MX_QK in e2e.
- The nightly e2e overlay k5q182 (TPOT 9.93 -> 8.68) used round-2 smla 7c59eef, which has no MX_QK code: that result is clean.

**alk16 activation.** alk16 (overlay idx4 = the fix) dispatched rows 180/192/240 to MX_QK exactly like idx2, so "not activated" is refuted at dispatch level.
- No stale Triton binary is possible: the cache key covers both edited sites.
- Kernel-level replay proof is OPEN.

**Arithmetic on the gap.**
- The fixed kernel is not slower per call, and smla kernel time cannot explain the ~1.8 ms bin 21-40 difference.
- Using the max-over-DP graph-bs proxy (the DPA CUDA-graph key), broken-MX arms are faster only in buckets where MX graphs replay.
- Same-name MoE kernels are ~14% faster per call in overlay idx2 than in AKLR-on. Cause OPEN; there are two confounds: broken-output routing, and the topk overlay.

**Real gap.** AKLR-on vs the accuracy-correct overlay is 30.63 (gn15) vs 30.14 (alk16) = 0.49 ms. These are single runs with different kits. Every earlier ~2.2 ms gap figure, and the "forced smla closes 74-79%" figure, involved broken-MX arms.

## 2. Phase 0 (GPU), crusoe v3-155 (crsuse2-m2m-v3-155, job 401895), 2026-12-10 02:14-02:17Z
Eager overlay smla at n=180/192/240, image `lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca...`. Results: `results/phase0/SUMMARY.md`. The Triton cache scan is in `triton_*.md`.

| kernel | SQNR on the >2 GiB pools (eps64/128/256) | small pool | inv_rope n=180 us (MX on / MX off) |
|---|---|---|---|
| idx2 (5385992, broken) | 4.6-5.1 dB, 0/3 pass | 36.0-36.7 dB | 54.11 / 54.57 |
| idx4 (c02_exact64 fix) | 36.0-36.7 dB, 3/3 pass | 36.0-36.7 dB | 52.71 / 54.89 |

The contract minimum is 25 dB. MX off is 51-53 dB.

**The op-level fix is lossless.** idx4 MX is 3-7% faster than MX off (inv_rope n=180/192/240: 1.075 / 1.033 / 1.040) and faster than the broken kernel.

## 3. rid 18 (launched 02:17:21Z, in progress)
Kit `scripts/kit_force_v3b/`, staged on NFS as `gap_20261210d`, sha256 OK. Arms on / ovl2 / ovl4 / ovl3 in two rounds, A B C D A B C D.

Each arm collects:
- 3 calibprof windows x 40 VERIFY steps;
- SGLang expert-distribution recorder (MOE_REC_OK on this image);
- text sample;
- raw traces synced to NFS.

The waiter releases the pool request at the end. The plan is in `scripts/RUNPLAN.md`. Results will become part 26.

## Files
- `results/audit_20261210/`: AUDIT.md, scripts (per_running, step_by_maxdp, bin_by_graph_bs, global_bs, osl_mismatch), outputs, and the D-log extracts `dlines/`, `data/`, `raw/` (large; not committed).
- `results/phase0/`: SUMMARY.md, jsonl per lane, Triton cache scans, logs. `results/phase0.tgz` is the fetched stream.
- `scripts/kit_force_v3b/`: the kit exactly as staged and run (NFS `gap_20261210d`). `scripts/RUNPLAN.md`.
