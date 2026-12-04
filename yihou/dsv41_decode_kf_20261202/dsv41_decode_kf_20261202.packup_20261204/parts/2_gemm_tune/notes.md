# Notes: gotchas and wrong turns (what / why / how / context)

1. **Tuning the group32 CSV is inert.** What: dense MXFP8 GEMMs take their tile from the Triton JSON family W32X32; the CSV
   row's kernelId/splitK are not passed on. Why it matters: a CSV retune (the usual gemm_retune KB path) changes nothing.
   How found: code read (inputs/GEMM_TUNE_LIST.v2.md finding 1 with file:line chain). Context: prep, 2026-12-02.
2. **Sweep tool lacks the W32X32 family** at aiter 581579ab -> registration patch (patches/NOTES.md). Validated only by the
   wo_b M144 installed-time match.
3. **Sweep "installed" baseline at a newly inserted bound is not the shipped tile.** What: sweep2_5120x8192.log reports
   M=6 "2.999x vs installed 29.696 us", while the before-table times the shipped tile for M=6 at 10.507 us (its bucket carries a
   `packed` sub-config). How handled: the verdicts use the before-table (`results/local/vs_before.md`), not the sweep's own
   speedup column (`results/local/sweep_table.md` "installed us" can differ). Cause of the 29.7 us not investigated.
4. **Incomplete per-M rounds.** sweep2_5120x8192.log: "M=12: timed on several GPUs but the final round is missing; rerun the
   sweep. Skipped." The first-pass (g3_sweep1/2) M lists were cut by the g3_relaunch re-plan; only wo_b and gate_up kept M6/M12
   data from it (57 final_rounds files).
5. **Node idle gaps (coordination/team-polls.md (copy: `../../spec/team-polls.md`)).** 17:52Z: sweep drivers had exited ~17:45Z, node all-idle, teammate unaware
   (lead intervened). 18:20-18:30Z: GPUs 0-3 idle after the A/B (manual hand-start gap) -> rule: chain next work (g6-g9 chained).
6. **Container recreation.** g3_sweep1.sh stops and removes our own `yihou-dsv41-gemmtune` to add the `:ro` space mount; only
   our prefixed container.
7. **B40 regression unexplained.** Tuned arm slower in both passes at B40 (+1.03%); only B8/B32 profiled. RESULT.md lists an
   untested candidate (cold-copy sweep timing favouring tiles that lose in-model); not verified.
8. **Profiling arms.** `g5_after_ab.sh` comment says "B8 L128k" but runs B "8 32"; profiled runs used the default PSTART 40 and
   5 steps (run_grid_t3.sh). A/B timing runs used PROF=0.
9. **Pass-to-pass noise.** A arm spread 0.1-0.9% between passes (RESULT.md) - B8-B32 deltas (-0.05..-0.47%) are inside it.
10. **After this step**, dense FP8 GEMM went to KF (mission.md 12-02 18:35Z and 12-03 rounds; GEMM KF reached 1.165/1.143x by
    round 2, other part). The draft wq_a tuned file was not shipped anywhere in this part.
