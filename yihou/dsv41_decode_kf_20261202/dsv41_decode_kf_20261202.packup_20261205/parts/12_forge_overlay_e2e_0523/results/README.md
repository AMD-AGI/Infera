# results - part 12

| path | what | source |
|---|---|---|
| `nfs_v3158/crsuse2-m2m-v3-158/pd/all.5way.md` | native / AKLR off / on / main table + #515 note (after_alk9.sh) | NFS `/shared_nfs/yihou/aklr_node_20261204/results/crsuse2-m2m-v3-158/pd/` |
| `.../pd/native.r10.native.md` | nax10 metrics + D step bins | same |
| `.../pd/all.r6.off-on.md`, `all.r6.main.md`, `all.r6.3way.md` | AKLR arms rid 6: metrics, D step bins, AKLR_TRACE per contract (served / fallback) | same |
| `.../pd/all.r11.overlay.md`, `all.r11.4way.md` | alk11 (Forge 3-op): metrics, D step bins, kfov activation report per pid | same |
| `.../pd/all.r12.overlay.md`, `all.r12.4way.md` | alk12 (Forge 5-op) | same |
| `.../pd/all.r5.on.md`, `go_*.log` | aln5 (old heads) and every arm's launcher log (incl. failed alk6/alk7/alk9) | same |
| `.../gate_idx{,2,3,4,5}/` | 1-GPU gate runs (gate_driver.log, b_smoke_kfov5.log, c_smoke_idx.log, d_smoke_topk_path.log in gate_idx5) | same |
| `.../combined.log`, `after_*.log`, `logs/`, `prep/`, `validate/`, `export/` | pass logs, node prep (image digest/stack), AKLR validate pointers, aln5 AKLR export | same |
| `run_dirs/s16-<tag>-2p1d4-stickyp2-mr1024-m085d084{,-c320}/` | all run-dir files <= 1.1 MB: cmd.txt per engine, aklr_arm.txt (arm, overlay mounts/env), s3.log, smoke.json, kfov reports (d0/kfov), aklr_trace_*.txt, bench/inferencex_result.json, client.log, metrics | NFS `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/` |
| `run_dirs_logs_gz/<tag>.d0.server.log.gz` | D server.log of each arm (gzip -c of the NFS file) | same |
| `kfov_hits_alk11_alk12.md` | per-op kf vs orig hits, activation report and last state dump | `../scripts/kfov_hits_table.py` on `run_dirs/*/d0/kfov` |
| `arm_deltas.md` | % deltas vs native and vs AKLR on | `../scripts/arm_deltas.py` |
| `refs/big_files_{sizes,sha256}.txt` | run-dir files > 1.1 MB not copied | computed on NFS 2026-12-05 |

Tags: nax10 native, alf6 AKLR off, aln6 AKLR on, alm6 AKLR main, alk11 Forge 3-op, alk12 Forge 5-op, alk9 (4-op, died at D
startup), alk7 (idx-off, died at D startup). alk6 never started engines (in-arm topk build failed 07:40:27Z; its run dir holds only aklr_arm.txt + overlay_topk_build.log, copied).
