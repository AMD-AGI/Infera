# Part 27: rid 18 final (2 rounds) + AKLR smla coverage measurement (crusoe v3-155, 2026-12-10)

Node: crsuse2-m2m-v3-155, job 401895.

Image: `lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5`.

## 1. rid 18 final (02:17-09:38Z, GAP_PASS_DONE)

Setup:
- 2 rounds, 4 arms, interleaved, all on one node with one kit.
- 3 calibprof windows per arm.
- The MoE recorder is on in every arm, adding ~4.8 ms/step.
- Tables: `results/results_gap_20261209/pd/` (`gap.r18.md`, `moe.r18.md`, `kfov.r18.md`, `all.r18*.md`).

| arm | TPOT p50 r1 / r2 | bin 21-40 median r1 / r2 |
|---|---|---|
| on (AKLR-on, old) | 10.30 / 10.27 | 35.39 / 35.08 |
| ovl2 (overlay, broken MX_QK) | 9.15 / 9.08 | 31.55 / 31.44 |
| ovl4 (overlay, fixed) | 10.01 / 9.93 | 34.46 / 33.94 |
| ovl3 (overlay, MX off) | 10.01 / 10.14 | 34.33 / 34.59 |

Per-op results, pooled over rounds (from `gap.r18.md`):

**Broken vs fixed overlay (ovl2 vs ovl4).** The kernel-sum gap is -2.13 ms/iter:

| component | diff (ms/iter) |
|---|---|
| moe | -1.76 |
| smla | -0.02 |

Routing L1 distance to the on arm is 0.81 for ovl2, against 0.08 for ovl4 and 0.05 for ovl3. This replicates part 26: the routing collapse is the source of the broken kernel's speed.

**AKLR-on vs fixed overlay (on vs ovl4).**
- KPI gap: 1.08 ms.
- Window wall gap: 0.20 ms.
- Kernel-sum gap: -0.02 ms.

| component | diff (ms/iter) | AKLR is |
|---|---|---|
| smla | +1.00 | slower |
| other + router_topk | +0.30 | slower |
| gemm | -0.39 | faster |
| indexer | -0.42 | faster |
| collective | -0.26 | faster |
| elementwise | -0.22 | faster |

About 0.9 ms of the KPI gap lies outside the profile windows. It is not attributed (OPEN).

## 2. smla coverage measurement

`aklr validate --validators audit,bench`, on GPUs 0 and 1 in parallel. Results: `results/results_smla_cov_20261210{b,c}/smla_cov/` (`rows.tsv`, `summary.txt`, measured schemas).

Two trees were measured:
- **cov** = 76f023c26 (`patches/0001-*`): #512 109aabc52 plus the page-256 schemas inv_rope 140e3f9d and plain 08f1ec33. Bench pool: 60000 extra pages = 9 GB, past the 2 GiB buffer-load limit.
- **lean** = ce422ead8 (`patches/lean/0001-*`, EXPERIMENT): kernel.py only. It cuts 0-2 helper launches per call and keeps no state.

| schema | cov (rows 6-60 / 72-240) | lean (rows 6-60 / 72-240) |
|---|---|---|
| page-128 inv_rope | 0.872-1.06 / 1.15-1.54 | 1.045-1.19 / 1.26-1.61 |
| page-256 inv_rope | 0.872-1.055 / 1.146-1.564 | **1.050-1.187 / 1.244-1.601** |
| page-256 plain | 0.999-1.159 / 1.124-1.585 | 1.222-1.325 / 1.236-1.625 |

- Accuracy passes on every schema and tree.
- Run a (page-256 at the trace's 350475 pages, 49 GB) was a platform_fault: OOM while binding the baseline. Run b is the 9 GB rerun.
- Lean page-256 inv_rope row 6 is exactly 1.050, at the threshold.

## 3. Next: rid 19 / rid 20 (running)

- **rid 19:** MoE recorder off, arms ovl4 then on, started 09:45Z.
- **rid 20:** the onfix arm = main + #510-#514 + lean/page-256 smla. smla-cov is building the inputs.

Results go to part 28.
