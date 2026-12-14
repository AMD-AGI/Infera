# r5 tool3 A/B + leave-one-out (node D, 2026-12-04 03:10-04:02Z)

Source: `nfs_v3182_r5/ab_table_r5.md` (copied verbatim from cluster A NFS t3_abc_20261203/v3182_r5). Step = decode step ms,
mean over runs of the per-run mirrored p50. Shape: L=131072, synthetic prefix tail 2048, OSL 256, accept 3.51 (realized 3.569
in every run, both arms). All 16 r5 runs rc=0, aiter_imports main=0 image=37 (results/node_logs/n182_r5.log).

| B/rank | A ms | X ms | delta | runs A/X |
|---|---|---|---|---|
| 8 | 21.245 | 19.613 | -7.68% | 1/1 |
| 32 | 33.373 | 31.475 | -5.69% | 4/2 |
| 40 | 37.251 | 35.318 | -5.19% | 1/1 |

B32 A spread over 4 runs: 33.310 / 33.432 / 33.420 / 33.331 (max-min 0.122 ms = 0.37%). X: 31.474 / 31.476.

User bar (12-04 ~01:40Z): step gain >= 10% -> e2e. Not met at any B. User 03:40Z still approved the c320 e2e (see mission.md).

## Leave-one-out at B32 (1 run each; ms saved by op = LOO - X; share = saved / A)

| op removed | LOO ms | saved ms | share of A |
|---|---|---|---|
| moe | 31.664 | 0.189 | 0.57% |
| indexer | 31.697 | 0.222 | 0.67% |
| smla | 32.183 | 0.708 | 2.12% |
| mhc | 32.209 | 0.734 | 2.20% |
| gemm | 32.036 | 0.561 | 1.68% |
| topk | 31.599 | 0.124 | 0.37% |

Sum of LOO savings 2.538 ms > total X saving 1.898 ms: the per-op savings are not additive (single runs; cause not measured).

## Hit counts
Per-run rank-0 hit dicts are in `nfs_v3182_r5/ab_table_r5.md` (last column). check_hits.py on the OSL-32 hit smoke
(absm5_b{8,32,40}) returned ok=True, no fail, no warn, all 6 ops hit (`nfs_v3182_r5/absm5_*/check_hits.json`, sums over 5 report files).
Derivation of every key vs architecture: `../source_docs/HITS_EXPECTED.md` (all keys match the derived totals at OSL 32).
At OSL 256 (r5) rank-0 gemm = 1464 vs 1338 at OSL 32; the 126 difference is consistent with 2 eager GEMMs per extra decode step
(HITS_EXPECTED) but that is arithmetic, not verified. Counters count eager + capture calls, never graph replays.
