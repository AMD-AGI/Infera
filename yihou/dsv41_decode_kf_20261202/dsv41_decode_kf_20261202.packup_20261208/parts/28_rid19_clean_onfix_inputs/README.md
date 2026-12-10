# Part 28: rid 19 (clean, no MoE recorder) + onfix inputs for rid 20 (2026-12-10)

## rid 19: overlay idx4 vs AKLR-on (old)
- Where and when: crusoe crsuse2-m2m-v3-155, job 401895, 09:45-11:37Z. GAP_PASS_DONE, failed=[].
- Setup: image cff45eca, 1 round, 3 calibprof windows per arm, MOE_REC=0.
- Tables: `results/gap_20261210d/results/crsuse2-m2m-v3-155/pd/`.

| arm | TPOT p50 | D step bin 1-20 | D step bin 21-40 |
|---|---|---|---|
| ovl4 (Forge overlay, fixed MX_QK; correct outputs) | 8.65 | 21.64 | 30.30 |
| on (AKLR main 648f7597 + PRs, measured_rid6) | 8.87 | 21.08 | 30.66 |

**Gap.** The KPI gap (on minus ovl4) is 0.38 ms. In the profile windows, AKLR is 0.40 ms faster in kernel sum and 0.28 ms faster in wall time.

**Per-op, ovl4 minus on (us/iteration):**

| op | ovl4 - on | faster arm |
|---|---|---|
| smla | -812 | overlay |
| other | -221 | overlay |
| router_topk | -90 | overlay |
| gemm | +511 | AKLR |
| indexer | +328 | AKLR |
| elementwise | +213 | AKLR |
| moe | +207 | AKLR |
| collective | +140 | AKLR |
| mhc | +78 | AKLR |

The remaining smla deficit is AKLR coverage (part 27).

## Node lost to idle release
v3-155 was idle-released at 12:01:33Z, 24 min after rid 19 ended. The rid 20 inputs were not ready, and I did not release the node or keep it busy myself.

## onfix inputs (for rid 20, not yet run)
Built by teammate smla-cov and staged at NFS `/shared_nfs/yihou/aklr_node_20261204/onfix_20261210/`. Copies of the README, prep script and SHA256SUMS are in `results/onfix_20261210/`.

**Checkout:** AMD-AGI/AKLR main a50c68485 with these merged in order (--no-ff), head 07e5737c9, 0 conflicts, CPU tests 633 passed:
- #510 171ed19e7
- #511 721f845af
- #513 c16771dce
- #514 ba7f49093
- lean ce422ead8 (= #512 109aabc52 + page-256 schemas + fewer-launch kernel.py)

**Measured dir, 14 files:**
- From measured_rid6: moe, indexer x3, mxfp8_linear x5, hc_boundary_norm.
- Lean smla: page-128 0372613d/a49a554b and page-256 9a6be1d7/113dd8a9, from part 27 runs b/c.

**Caveat:** onfix vs on also changes the AKLR core base (a50c68485 vs 13fecdce). The non-smla measurements were not re-done on a50c68485.
