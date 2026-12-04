# Assets of part 2 (GEMM retune) and where they live (checked 2026-12-04)

Locations: L = local workspace `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/` (git-UNTRACKED at HEAD
02a3ff5f8, so not in any commit); N = crusoe NFS `/shared_nfs/yihou/dsv41_decode_kf/`; K = this packup part.

| Asset | Copies | Second copy? |
|---|---|---|
| Tuned family dir `tri_w32x32_final/` (20 JSONs) + `tri_w32x32_final.sha256` | L `measure/gemm_tune/results/`, N `gemm_tune_out/` and `node_v3200_final/gemm_tune/`, K `results/local/` (sha256 -c: all OK) | yes |
| Shipped family copy `tri_w32x32_orig/` (19 JSONs, from image aiter 581579ab) | N `node_v3200_final/gemm_tune/`, K `results/nfs_node_v3200_final/` (and inside the image) | yes (was single-copy on N before this pack) |
| Draft wq_a tuned file `GEMM-AFP8WFP8_A32_W32X32-N=1280-K=5120.json` (the only clear win) | inside tri_w32x32_final (L, N x2, K) | yes |
| tool3 A/B runs `t3ab{A,B}{1,2}_b{8,16,32,40}_l128k`, profiled `t3abP{A,B}_b{8,32}_l128k` | L `measure/gemm_tune/results/ab/`, N `results_ab/` (72 files; json sha256 identical to L), K `results/local/ab/` | yes |
| A/B node logs `ab.log`, `ab_prof.log` | N `node_v3200_final/node_logs/`, K `results/nfs_node_v3200_final/node_logs/` | yes (was N-only) |
| Before-table `before.lane{0..3}.txt` + lane inputs | L, N (gemm_tune_out, node_v3200_final/gemm_tune/before), K | yes |
| Sweep full logs `sweep2_*.log`, `sweep_*.log`, `final_rounds/*.final.jsonl` (57) | N `node_v3200_final/gemm_tune/`, K `results/nfs_node_v3200_final/` | yes (was N-only) |
| Sweep summaries `sweep_logs/*.summary.txt`, `sweep_table.md`, `vs_before.md`, `ab_table.md` | L, N `gemm_tune_out/` (summaries), K | yes; `sweep_table.md`/`vs_before.md`/`ab_table.md`: L + K only |
| Patched `kernels.py`, `space_dsv41.py` as run | N `node_v3200_final/gemm_tune/`, K | yes (was N-only) |
| Patches (`tuning_kernels_w32x32.py.txt`, `space_dsv41.py.patch`) | L `prep/patches/`, `measure/gemm_tune/`; N `gemm_tune_src/`, `gemm_tune_out/`; K `patches/` | yes |
| Scripts g0-g4 | L `measure/gemm_tune/`, N `node/`, K | yes |
| Scripts g5-g9 (chained) | N `node_v3200_final/gemm_tune/`, K (g5 also in `scripts/gemm_tune/`) | yes (was N-only) |
| Tune list v2, gemm_shapes.csv, tune_inputs, prep scripts | L `prep/`, N `gemm_tune_src/prep/` (incl. tune_inputs/), K `inputs/`, `scripts/prep/` | yes |
| RESULT.md (original write-up) | L, K `results/RESULT.orig.md` | yes (L + K, both local disk; not on N) |
| Node-local work dir `/mnt/m2m_nobackup/yihou/dsv41_decode_kf/gemm_tune` (tri_runs/, sweep run records) on v3-200 | gone (node cleaned and released 12-02 19:15Z per mission.md) | `tri_runs/` raw records were NOT checkpointed; only final_rounds + logs survive |

Single-copy / at-risk:
- L and K are on the same local disk; anything marked "L + K only" (sweep_table.md, vs_before.md, ab_table.md, RESULT.md) has no
  off-host copy. Recommend syncing K to crusoe NFS or committing it.
- Sweep raw run records (`tri_runs/d1`, `d2`, `probe`) are lost; not reproducible except by rerunning the sweep.
