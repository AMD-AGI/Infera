# Part 24: validate3, alk16 (accuracy-correct overlay e2e), gap pass rid 15 (crusoe v3-117, 2026-12-09)

All three ran on one node: crusoe `crsuse2-m2m-v3-117`, spur job 399723, pool request r-1209213249-9724.
- Hold: 2026-12-09 ~13:30Z to 17:56Z.
- The pool daemon idle-released the node 23 min after rid 15 ended. Nothing was lost: results had already synced to crusoe NFS.

Image for all three: `lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5`.

Common to the e2e runs (alk16 and rid 15):
- Workload: c320 AgentX, 2P1D, D = TP4/DPA4/EP4.
- D accept is simulated (`SGLANG_SIMULATE_ACC_LEN=3.51`).

## Purpose
User request 2026-12-09:
1. Ignoring accuracy, confirm that smla is ~80% of the AKLR-on vs Forge-overlay decode gap, and locate at least 90% of the gap.
2. Fix the smla accuracy problem.

Context: the fix was found in part 22, the MX_QK `c02_exact64` change, pushed to AKLR PR #512 as b5edcc4d9. The part 20 gap was 2.23 ms D step in bin 21-40.

## Results

### 1. validate3: `aklr validate --validators audit,bench`, 2 dsv4_sparse_decode schemas
Source: `results/gap_20261209_results/v3-117/validate3/summary.txt`.

| tree | 11-row schemas (accuracy) | 10-row schemas (accuracy) |
|---|---|---|
| PR 061ebd0e3 (MX_QK as shipped) | 8/11, 8/11 | 10/10, 10/10 |
| F1 (MX off) | 11/11, 11/11 | 10/10, 10/10 |
| mxfix (b5edcc4d9) | 11/11, 11/11 | 10/10, 10/10 |

mxfix bench speedups are in the same ranges as F1, for example 1.149-1.544 vs 1.152-1.503 on the inv_rope 11-row schema.

### 2. alk16: overlay idx4 (= idx2 + MX_QK fix), no AKLR
Source: `results/force_20261208b/results/crsuse2-m2m-v3-117/pd/all.r16.overlay.md`.
- TPOT p50 8.67 / p90 10.52 ms.
- tok/s/GPU 193,607.
- D step median: bin 1-20 21.82 ms, bin 21-40 30.14 ms.
- accept 3.508.

| arm | node | TPOT p50 | D step bin 21-40 |
|---|---|---|---|
| AKLR-on aln13 (part 20) | v3-027 | 8.67 | 30.11 |
| overlay idx2 (broken MX_QK) alk14 (part 20) | v3-027 | 7.97 | 27.88 |
| overlay idx4 (MX_QK fixed) alk16 | v3-117 | 8.67 | 30.14 |

Caveats:
- alk16 vs aln13 is a cross-node comparison.
- The kfov state files that would prove which overlay ops served were node-local; only their listing survives in the md.

### 3. rid 15 gap pass (kit_force_v3b as staged 14:01Z; one calibprof window of ~1.2 s per arm)
Source: `results/gap_20261209b/results/crsuse2-m2m-v3-117/pd/{all.r15.gap.md,gap.r15.md,gap.r15.json}`.

Arms, all on the same node:
- **on** (gn15): AKLR main + our PRs.
- **forces** (gs15): on + forced smla rows, including the MX_QK rows that fail accuracy.
- **overlay** (gk15): overlay idx2.

| metric | on | forces | overlay |
|---|---|---|---|
| TPOT p50 ms | 8.82 | 8.28 | 8.11 |
| D step bin 21-40 median ms (window excluded) | 30.63 | 28.84 | 28.38 |

KPI gap on-overlay: 2.25 ms.
- on-forces: 1.78 ms, i.e. 79% of the gap. Part 20 on v3-027 gave 74%.
- forces-overlay: 0.47 ms.

Profile-window attribution, from `gap.r15.md`. The single window does not reproduce the KPI gaps:
- **Wall-gap mismatch.** The window wall gap is 0.80 ms for on-overlay, and -1.57 ms for on-forces, where forces is slower inside its window.
- **Low attributed share.** For on-overlay, named components cover 40% of the KPI gap; the target was 90%.
- **Window noise is large.** The same-named MoE kernels differ by up to 14% between arms (`mfma_moe1_silu_mul_*`: on 5608 / forces 5379 / overlay 4702 us/iter). The per-rank batch sizes in the windows also differ.

The kernel row that does differ by construction is smla: `sparse_attention` sums to on 2378.5 / forces 2303.5 / overlay 1680.9 us/iter. The kernel mix differs per arm; see the gap.r15.md smla table.

**Status: question 1 answered at KPI level only.** Forcing smla closes 79% / 74% on two nodes. The rest is not attributed per op. A multi-window pass is needed; the raw traces of rid 15 were node-local and are gone.

## Files
- `results/gap_20261209_results/v3-117/validate3/`: validate3 reports, logs and measured schemas, from crusoe NFS.
- `results/force_20261208b/results/crsuse2-m2m-v3-117/`: alk16 pass log, gate logs, prep, `pd/all.r16.*.md`.
- `results/gap_20261209b/results/crsuse2-m2m-v3-117/`: rid 15 pass log, gate, calib build and smoke, and `pd/` (KPI tables, `gap.r15.{md,json,log}`, per-arm go logs).
- `results/{nfs_results,alk16}.tgz`: the two streams the dirs above were extracted from, kept as fetched.
- `scripts/as_run/kit_force_v3b/`: the kit as staged on NFS and run for rid 15 (also `calib_build_only.sh`).
- `scripts/kit_force_v3b_local_20261210/`: the local source kit at packup time. It has later edits by the fixer agent (burn_node.sh, calib changes) and is NOT what ran.
- `scripts/v3117_next_20261209.sh`: the chain from validate3 to alk16 launch.
- `REPRODUCE.md`, `notes.md`.
