# Notes, part 25

**Simulated accept hides wrong attention.**
- What: with `SGLANG_SIMULATE_ACC_LEN` and a trace-forced OSL, a numerically broken smla (5 dB) produced no visible quality signal. Four e2e "gains" were partly measured on wrong outputs.
- How to apply: every new kernel in an e2e overlay needs an eager accuracy check at e2e pool sizes, and the pool must be > 2 GiB here. A small-pool Forge measure (36.7 dB) did not catch this.

**Bin by the max-over-DP graph bs.**
- What: own-rank bs is the wrong key under DPA. The CUDA-graph key is the max over DP ranks.
- Context: an investigator's own-rank binning was refuted by the verifier for this reason.

**Launcher trap: the kit directory changed under me.**
- What: launch.sh copies `$FNFS/kit_force_v3b` from env.sh. The fixer edited FNFS locally before staging, so my first launch failed with `cp: cannot stat gap_20261210c`.
- How to apply: launch only from a kit whose FNFS stage exists.
- The interim rid 17 (old kit, idx4 only) was started from the node-local copy and then stopped by PGID after ~1 min. It has no results.
