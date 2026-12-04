### results/nfs_results/results/crsuse2-m2m-v3-221/validate/all.pr.20261204-151909/validation-report/report.md

AKLR validation: passed | head `c5d8d2ae6e75` · base `43c6b8b47640` · MI355X gfx950 ×8 · rocm 7.15.26333 · torch 2.11.0+rocm10.0.0 · flydsl 0.5.0

| op | schemas | workloads | passed | not_faster (demoted) | numeric_mismatch (demoted) | platform_fault | speedup min / median / max (all rows with a number) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mhc | 1 | 21 | 18 | 0 | 3 | 0 | 1.69 / 1.84 / 1.98 |
| gemm | 5 | 73 | 66 | 7 | 0 | 0 | 1.00 / 1.20 / 1.73 |
| smla | 2 | 42 | 30 | 12 | 0 | 0 | 0.87 / 1.11 / 1.44 |
| indexer | 3 | 63 | 63 | 0 | 0 | 0 | 1.23 / 2.36 / 7.38 |
| moe | 1 | 21 | 2 | 19 | 0 | 0 | 0.97 / 1.02 / 1.12 |

### results/nfs_results/results/crsuse2-m2m-v3-136/validate/all.pr.20261204-143849/validation-report/report.md

AKLR validation: passed | head `1199e61fd57a` · base `61fb0fce43f8` · MI355X gfx950 ×8 · rocm 7.15.26333 · torch 2.11.0+rocm10.0.0 · flydsl 0.5.0

| op | schemas | workloads | passed | not_faster (demoted) | numeric_mismatch (demoted) | platform_fault | speedup min / median / max (all rows with a number) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mhc | 1 | 21 | 18 | 0 | 3 | 0 | 1.68 / 1.84 / 1.98 |
| gemm | 5 | 73 | 66 | 7 | 0 | 0 | 0.99 / 1.19 / 1.78 |
| indexer | 3 | 63 | 63 | 0 | 0 | 0 | 1.22 / 2.36 / 7.35 |
| moe | 1 | 21 | 2 | 19 | 0 | 0 | 0.98 / 1.02 / 1.11 |

### results/nfs_results/results/crsuse2-m2m-v3-136/validate/all.pr.20261204-133531/validation-report/report.md

AKLR validation: aborted (bench) | head `d0327461e15b` · base `61fb0fce43f8` · MI355X gfx950 ×8 · rocm 7.15.26333 · torch 2.11.0+rocm10.0.0 · flydsl 0.5.0

| op | schemas | workloads | passed | not_faster (demoted) | numeric_mismatch (demoted) | platform_fault | speedup min / median / max (all rows with a number) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mhc | 1 | 21 | 18 | 0 | 3 | 0 | 1.67 / 1.84 / 1.98 |
| gemm | 5 | 73 | 68 | 5 | 0 | 0 | 1.00 / 1.21 / 1.75 |
| smla | 2 | 42 | 0 | 0 | 0 | 42 | - |
| indexer | 3 | 63 | 63 | 0 | 0 | 0 | 1.23 / 2.36 / 7.40 |
| moe | 1 | 21 | 2 | 19 | 0 | 0 | 0.97 / 1.02 / 1.13 |

### results/nfs_results/results/crsuse2-m2m-v3-136/validate/mhc.pr.20261204-140737/validation-report/report.md

AKLR validation: passed | head `753e54610a34` · base `61fb0fce43f8` · MI355X gfx950 ×4 · rocm 7.15.26333 · torch 2.11.0+rocm10.0.0 · flydsl 0.5.0

| op | schemas | workloads | passed | not_faster (demoted) | numeric_mismatch (demoted) | platform_fault | speedup min / median / max (all rows with a number) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mhc | 1 | 21 | 18 | 0 | 3 | 0 | 1.67 / 1.84 / 2.02 |

### results/nfs_results/results/crsuse2-m2m-v3-136/validate/gemm.pr.20261204-140737/validation-report/report.md

AKLR validation: passed | head `bdd6566976ea` · base `61fb0fce43f8` · MI355X gfx950 ×2 · rocm 7.15.26333 · torch 2.11.0+rocm10.0.0 · flydsl 0.5.0

| op | schemas | workloads | passed | not_faster (demoted) | numeric_mismatch (demoted) | platform_fault | speedup min / median / max (all rows with a number) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gemm | 5 | 73 | 64 | 9 | 0 | 0 | 1.00 / 1.21 / 1.75 |

### results/nfs_results/results/crsuse2-m2m-v3-136/validate/indexer.pr.20261204-141005/validation-report/report.md

AKLR validation: passed | head `d37381b04443` · base `61fb0fce43f8` · MI355X gfx950 ×2 · rocm 7.15.26333 · torch 2.11.0+rocm10.0.0 · flydsl 0.5.0

| op | schemas | workloads | passed | not_faster (demoted) | numeric_mismatch (demoted) | platform_fault | speedup min / median / max (all rows with a number) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| indexer | 3 | 63 | 63 | 0 | 0 | 0 | 1.23 / 2.35 / 7.40 |

### results/nfs_results/results/crsuse2-m2m-v3-136/validate/moe.aiter.20261204-141142/validation-report/report.md

AKLR validation: passed | head `091875f2026f` · base `61fb0fce43f8` · MI355X gfx950 ×4 · rocm 7.15.26333 · torch 2.11.0+rocm10.0.0 · flydsl 0.5.0

| op | schemas | workloads | passed | not_faster (demoted) | numeric_mismatch (demoted) | platform_fault | speedup min / median / max (all rows with a number) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| moe | 1 | 21 | 3 | 18 | 0 | 0 | 0.97 / 1.02 / 1.13 |

### results/nfs_results/results/crsuse2-m2m-v3-136/validate/moe.pr.20261204-140916/validation-report/report.md

AKLR validation: passed | head `091875f2026f` · base `61fb0fce43f8` · MI355X gfx950 ×4 · rocm 7.15.26333 · torch 2.11.0+rocm10.0.0 · flydsl 0.5.0

| op | schemas | workloads | passed | not_faster (demoted) | numeric_mismatch (demoted) | platform_fault | speedup min / median / max (all rows with a number) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| moe | 1 | 21 | 2 | 19 | 0 | 0 | 0.97 / 1.02 / 1.12 |

