# LARGE_FILES - part 12

## Not copied (referenced; fetch with `spur_remote.sh 'tar -C <dir> -cf - <rel>' | tar -xf - -C <dest>`)
| what | absolute path (crusoe NFS) | size | sha256 | note |
|---|---|---|---|---|
| per-arm run-dir files > 1.1 MB (D/P server.log, router.log, stages.txt, overlay_topk_build.log, aiperf artefacts incl. `server_metrics_export.json` ~620 MB/arm) | `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-{nax10,alf6,aln6,alm6,alk11,alk12,alk9,alk7}-2p1d4-stickyp2-mr1024-m085d084{,-c320}/` | list with sizes: `results/refs/big_files_sizes.txt` | `results/refs/big_files_sha256.txt` (computed 2026-12-05 ~12:00Z) | D server.log of each arm IS kept, gzip'd, in `results/run_dirs_logs_gz/` |
| flydsl 0.4.2 unpacked tree (mounted at /kfov6_flydsl in alk12) | `/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx/flydsl042/` (and identical `overlay6_0523_idxoff/flydsl042/`) | 277,320,898 B, 187 files | aggregate `find . -type f -print0 \| sort -z \| xargs -0 sha256sum \| sha256sum` = 23144062d9e133792b350b4d203a6b06d491787249d46b85ca6ae02e755660ce (both dirs) | = PyPI wheel below, unzipped |
| flydsl 0.4.2 wheel | `/var/tmp/yihou/forge2_flydsl042/whl/flydsl-0.4.2-cp312-cp312-manylinux_2_27_x86_64.whl` (workstation) | 77,338,507 B | fa9adf075ae9dca48cffee8bc7b5ecde2d060b8a6dbf1d8152867f56766816bf | `pip download flydsl==0.4.2 --python-version 3.12 --only-binary=:all: --platform manylinux_2_27_x86_64` |
| flydsl 0.4.0 wheel (image version, comparison) | `/var/tmp/yihou/forge2_flydsl042/whl040/flydsl-0.4.0-cp312-cp312-manylinux_2_27_x86_64.whl` | 76,707,222 B | a9d71ea05977d785f7679246a9ac67c38f36325e7fa3c77a84a2ec4e50c0c90f | |
| forge2 local overlay trees with flydsl (07:46Z state) | `/var/tmp/yihou/forge2_flydsl042/overlay6_0523_idx{,off}/` | 271 MB each | - | superseded by the NFS dirs (08:52Z) |
| Forge r3 results archive | `/shared_nfs/yihou/dsv41_decode_kf/forge_status_r3/final_r3_20261204/forge_results.tgz` | 27,889,310 B | 63e0d8ab1e25fdcc785c65a2df329cbfd679855100d5267b503b640379f8c57a | the patches/bundles of the same pack ARE copied (`kernels/r3_final_pack/`) |
| gate topk build logs (duplicates) | `/shared_nfs/yihou/aklr_node_20261204/results/crsuse2-m2m-v3-158/gate_idx{,2,3,4}/a_topk_build.log` | ~2.9 MB each | gate_idx b26bc61d..., gate_idx2 36bd357c..., gate_idx3 56e53460..., gate_idx4 ae6252cd... | gate_idx5's copy is kept |
| port0523 dry-run outputs / local overlay copy | `yihou/dsv41_decode_kf_20261202/forge/port0523/{dry_20261205T0446*,dry_20261205T0513*,ovl_0523}` (this repo, untracked) | 5.8 MB / 72 KB / 5.8 MB | - | ovl_0523 = NFS overlay6_0523 at 08:52Z |
| built topk module | node-local `$LOC/overlay/<tag>/topk/module_moe_topk_kfmain.so` (gone with the node clean) | - | - | rebuilt per arm by build_topk_0523.sh |

## Copied although large-ish
- `kernels/topk/aiter_main_826369e9a_topk/` (2.6 MB, 138 files): kernel source tree the user asked to keep.
- `results/run_dirs/` (20 MB): every run-dir file <= 1.1 MB of the 8 arms (incl. -c320 bench dirs: inferencex_result.json,
  client.log, metrics_*.txt, server_metrics_export.csv).
- `results/nfs_v3158/` (7.7 MB).

## Copied by mistake (needs a decision; nothing was deleted)
- `integration/nfs_overlays/overlay6_0523_idxoff/flydsl042/` (~254 MB, partial: `*.so` excluded) - my tar exclude covered
  only the idx dir's flydsl042. It is a duplicate of the referenced NFS tree above and should not be committed. Deleting it
  needs the lead's/user's OK (task rule: no deletes). Exclude it from any git add.
- `/tmp/yihou_p12_big.txt` (workstation, 63 lines, file sizes) - a scratch file I wrote outside the part dir; its content is
  copied to `results/refs/big_files_sizes.txt`. Not deleted (same rule).
