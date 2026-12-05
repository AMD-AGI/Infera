### results/nfs_results/results/crsuse2-m2m-v3-158/validate/all.pr.20261205-035013/validation-report/report.md

AKLR validation: passed | head `c5d8d2ae6e75` · base `43c6b8b47640` · MI355X gfx950 ×8 · rocm 7.15.26333 · torch 2.11.0+rocm10.0.0 · flydsl 0.5.0

| op | schemas | workloads | passed | not_faster (demoted) | numeric_mismatch (demoted) | platform_fault | speedup min / median / max (all rows with a number) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mhc | 1 | 21 | 18 | 0 | 3 | 0 | 1.69 / 1.85 / 1.98 |
| gemm | 5 | 73 | 68 | 5 | 0 | 0 | 0.99 / 1.21 / 1.73 |
| smla | 2 | 42 | 30 | 12 | 0 | 0 | 0.87 / 1.10 / 1.44 |
| indexer | 3 | 63 | 63 | 0 | 0 | 0 | 1.22 / 2.36 / 7.42 |
| moe | 1 | 21 | 3 | 18 | 0 | 0 | 0.97 / 1.03 / 1.11 |

### results/nfs_results/results/crsuse2-m2m-v3-158/validate/all.pr.20261205-045223/validation-report/report.md

AKLR validation: passed | head `648f7597aacf` · base `13fecdce7427` · MI355X gfx950 ×8 · rocm 7.15.26333 · torch 2.11.0+rocm10.0.0 · flydsl 0.5.0

| op | schemas | workloads | passed | not_faster (demoted) | numeric_mismatch (demoted) | platform_fault | speedup min / median / max (all rows with a number) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mhc | 1 | 21 | 21 | 0 | 0 | 0 | 1.81 / 2.02 / 2.21 |
| gemm | 5 | 118 | 112 | 6 | 0 | 0 | 0.91 / 1.22 / 1.75 |
| smla | 2 | 42 | 25 | 11 | 6 | 0 | 0.86 / 1.12 / 1.51 |
| indexer | 3 | 63 | 63 | 0 | 0 | 0 | 1.23 / 2.25 / 8.80 |
| moe | 1 | 21 | 2 | 19 | 0 | 0 | 0.97 / 1.02 / 1.13 |

