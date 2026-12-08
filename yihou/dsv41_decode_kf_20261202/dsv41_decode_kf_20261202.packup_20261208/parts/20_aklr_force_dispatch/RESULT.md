# Forced-dispatch result (2026-12-08, crusoe crsuse2-m2m-v3-027, job 395795, c320, 0.5.23 image, single runs, same node)

| arm | what differs | tok/s/GPU | TPOT p50/p90 ms | intvty p50 | D step 1-20 / 21-40 ms | accept |
|---|---|---|---|---|---|---|
| on (aln13) | AKLR main 13fecdce + 5 PRs (merge 648f7597), rid-6 measured | 193,831 | 8.67 / 10.22 | 91.61 | 20.97 / 30.11 | 3.509 |
| forces (afs13) | + measured_merged: smla not_qualified+inaccurate forced (served 40 -> 84) | 197,203 | 8.16 / 9.62 | 95.32 | 20.97 / 28.45 | 3.505 |
| force (afo13) | + GEMM b2 per-shape preshuffle opt-out (472 served, 1220 no_workload -> unshuffled aiter) | 195,943 | 8.24 / 10.81 | 95.24 | 21.52 / 28.69 | 3.508 |
| overlay (alk14) | no AKLR, full Forge overlay overlay6_0523_idx (rerun of alk13) | 198,692 | 7.97 / 9.51 | 97.85 | 21.41 / 27.88 | 3.508 |

Sources: results_r13_r14/all.r13.4way.md, results_r13_r14/all.r14.overlay.md (copies of
/shared_nfs/yihou/aklr_node_20261204/force_20261208b/results/crsuse2-m2m-v3-027/pd/).
- Bin 21-40 gap on -> overlay = 2.23 ms; forcing smla closes 1.66 ms (74%); residual 0.57 ms. Forcing GEMM adds nothing (+0.24 ms).
- Bin 1-20: AKLR arms 20.97 ms are faster than the overlay 21.41 ms.
- The forced smla rows include 6 accuracy-failed workloads (perf-only); D uses SGLANG_SIMULATE_ACC_LEN=3.51 (accept simulated).
- alk13 died at D startup: JIT temp-file race in the overlay indexer port (/tmp/sglang_topk2tab, shared by 4 DP ranks); fixed copy
  /shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx2 (forge2, CPU-tested, not GPU-run). alk14 used the unfixed dir and passed.
- Node cleaned (4 literal yihou dirs via a root container) and released 2026-12-08 14:03Z.
