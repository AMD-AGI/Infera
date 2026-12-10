# Notes, part 24

- **A single profile window cannot resolve a ~2 ms D-step gap.**
  - What: each arm has one ~1.2 s calibprof window (39 iterations per rank). The window wall gap does not match the D-log KPI gap: on-overlay 0.80 vs 2.25 ms; on-forces -1.57 vs +1.78 ms.
  - Evidence: identical MoE kernels differ by up to 14% between arms.
  - Context: the kit verifier predicted this before the run (per-iteration SD 6.24 ms; rank windows differ by 2 ms).
  - How to apply: take many windows per arm, interleave the arms, and report SE.
- **KPI-level smla share replicates; per-op attribution does not exist yet.** Forcing smla closes 79% on v3-117 (rid 15) and 74% on v3-027 (part 20).
- **alk16 equals AKLR-on.** With the MX_QK fix, overlay idx4 gave TPOT 8.67 / bin 21-40 30.14 ms, the same as aln13 (8.67 / 30.11, on another node). No same-node A/B has been run yet. Which overlay ops served is not proven: the kfov files were node-local.
- **Raw traces were node-local and were lost at release.** `sync_results` copies only `$RES`, so the calib traces under `/mnt/m2m_nobackup/yihou/dsv41_sgl/<run>/d0/tmp/calib` never reached NFS.
  - How to apply: either sync the raw traces, or run the analysis to completion on the node before release.
- **The image_facts.env permission bug.** See REPRODUCE step 3.
- **Idle-release incidents.**
  - At 14:27-14:43Z, between alk16's end and rid 15, the node sat idle. gpu-burn on GPUs 6,7 was refused because the P engines still held VRAM. The pool also does not accept burn as a way to reset the idle clock; that question is open with the user. rid 15 started 16 min after the load stopped.
  - After rid 15 ended at 17:33Z I did not release the node. The daemon released it at 17:56Z.
