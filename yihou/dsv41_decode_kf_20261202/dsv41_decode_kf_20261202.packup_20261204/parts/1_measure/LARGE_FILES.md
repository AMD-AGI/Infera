# LARGE_FILES (not copied; > 4 MB, or logs > 1 MB). sha256 computed 2026-12-04. User decides.

## Local (workstation, /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/measure/)
| path | bytes | sha256 | why it matters |
|---|---|---|---|
| results/e2e_v200mp/d0_decode_batch_lines.log | 1,452,358 | 0c1c5105bb014b2ad46e3ea01aedca5e77818726cba91d37ad5abf7c78db7c5d | v200mp D "Decode batch" lines = input of steptime_bins.txt (D step per running bin); extracted from NFS d0/server.log (below) |
| calibprof/stage/rocprof-sdk-src.tar.gz | 68,698,391 | cf0f8e17ae99a8c841acf6166c91bc3989092e2e1605e49c7b78c99e793baf61 | packed fork source (ae7c95f4 + 13 submodules) the node build used; offline-buildable. Also on NFS calib_profiler/stage/ |
| calibprof/stage/wheels/cmake-3.31.10-...manylinux2014_x86_64.whl | 27,808,794 | 2f766bb46367e5e0559fa33184653754bce044583a06014dcaebf8e6dff8a1f1 | build tool wheel (public on PyPI). Also on NFS |
| calibprof/stage/wheels/ninja-1.13.2-...whl | 183,365 | 65a24341b5ac09fcadcc37082660be40a94174e51a937fabf6e2cae26225fa2c | small, not copied because it is a public PyPI artifact in stage/ |
| calibprof/repo/ (dir) | ~613 MB (du) | n/a (git clone, HEAD ae7c95f4aa81330c1c5e05a5ee3ebc7977d8496b) | blobless sparse clone of jiejingzhangamd/rocm-systems; re-clonable |
| gemm_tune/ (dir) | 7.4 MB (du) | n/a | step-3 GEMM retune workspace (other part); node outputs in node_v3200_final/gemm_tune (copied here) |

## crusoe NFS (read via spur_remote.sh)
| path | bytes | mtime (UTC) | sha256 | why it matters |
|---|---|---|---|---|
| /shared_nfs/yihou/dsv41_decode_kf/node_v3200_final/calib_traces/trace-31326.json | 75,763,936 | 2026-12-02 19:03 | f9748033110a9b17674c7d454acff2cac036da32716e02d6cfd6458b9e7360d5 | v200c2 calibrated json-tool trace, D rank 0 (20 VERIFY steps); raw evidence of every calib table. Matches results/calib_v200c2/traces.sha256 |
| .../calib_traces/trace-31327.json | 76,277,996 | 2026-12-02 19:03 | 2dbc315fe7bb40436ef48061b25988a9118e4b006d6afd18f8cf6f19a8ef41be | rank 1 |
| .../calib_traces/trace-31328.json | 76,359,612 | 2026-12-02 19:03 | 113b0449a4a674d9a0368fe440ebbd25f3e683019775a6c38952577d3357cdd7 | rank 2 |
| .../calib_traces/trace-31329.json | 76,322,347 | 2026-12-02 19:03 | 909124baa74a701fbf850ae262634d830d0e540bf1c60009e39f3d65924c6991 | rank 3 |
| /shared_nfs/yihou/dsv41_decode_kf/calib_profiler/stage/rocprof-sdk-src.tar.gz | 68,698,391 | 2026-12-02 15:04 | (same as local) | NFS copy of the fork source |
| /shared_nfs/yihou/dsv41_decode_kf/calib_profiler/stage/wheels/cmake-3.31.10-...whl | 27,808,794 | 2026-12-02 15:04 | (same as local) | |
| /shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-v200mp-2p1d4-stickyp2-mr1024-m085d084/d0/server.log | 3,607,891 | 2026-12-02 14:38 | 0cc3660351def3d4ceb3cd8623a545e1d9086f75fb16e14bdc52748bd6b21644 | v200mp D log (step-time source, parity reference 34.6 ms) |
| .../s16-v200mp-.../p0/server.log | 4,225,886 | 2026-12-02 14:36 | 07dd6e29fd1abbe32d7cc78e263d9565db40b39c45f41090aa15d1780bd15784 | P0 log |
| .../s16-v200mp-.../p1/server.log | 4,135,781 | 2026-12-02 14:37 | c30accfc29b201cfe97d1ee8e219c8735e618625c50c2a2b2c11b50bf78db544 | P1 log |
| .../s16-v200mp-.../router.log | 9,608,627 | 2026-12-02 14:39 | b76dd2902628f1e6ad801e81ab24d0d05640d2f89eb1846a1d63b07109de2178 | router log |
| .../s16-v200mp-.../stages.txt | 72,560,744 | 2026-12-02 14:38 | cf5c417e0b18deee811b29ce4642b0fbe930a256eb008decedd23a6d8fc06650 | 15 s metrics scrape of all engines (running, queues, KV) |
| .../s16-v200mp-...-c320/bench/aiperf_artifacts/profile_export.jsonl | 91,196,353 | 2026-12-02 14:33 | f87cb910096fb88c7395c392a4ecfcda75b9220d0668feb7fb54dcc41f2e3dbc | per-request client records (score source) |
| .../-c320/bench/aiperf_artifacts/profile_export_aiperf_timeslices.csv | 64,983,556 | 2026-12-02 14:34 | befb1cf55295c054dce3dca771e37af053e9def93d6f95b29fdb5ab63082d9be | client timeslices |
| .../-c320/bench/aiperf_artifacts/profile_export_aiperf_timeslices.json | 28,003,692 | 2026-12-02 14:34 | a990bb70631e9130852c91c0911ad0607b28b287bf6b8dad5a05dbc575cd47c7 | same, json |
| .../-c320/bench/aiperf_artifacts/server_metrics_export.json | 647,240,964 | 2026-12-02 14:34 | fe31aee415760d9cbd008c7998cd857f91bb8f9a53252cb58f3a3f1e3a636945 | server metrics during bench |
| /shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-v200c2-2p1d4-stickyp2-mr1024-m085d084/d0/server.log | 2,395,563 | 2026-12-02 17:05 | 013a29727a129728c320bbe1221881298a67d2c07afa1b7d2022fdca915033c8 | v200c2 D log (AITER_LOG_TUNED_CONFIG shapes -> aiter_tuned_shapes.txt) |
| .../s16-v200c2-.../p0/server.log | 1,898,693 | 2026-12-02 17:03 | d821348dd678d6729bf02a235fa5b35a1770e50075154d43f21d6b02a96d9f59 | P0 log |
| .../s16-v200c2-.../p1/server.log | 1,840,092 | 2026-12-02 17:03 | 5e0a00b80238f8b097ec8990b2b6d43dfcf09ff3c7e779c6f3c444565ed1ae61 | P1 log |
| .../s16-v200c2-.../router.log | 2,532,221 | 2026-12-02 17:07 | f3824a2439595642bea9ab6c0468aa0e37f06390c5d306a502474c4d3f67de0a | router log |
| .../s16-v200c2-.../stages.txt | 37,886,658 | 2026-12-02 17:02 | f2743daa14251bab46cb291081ac44d6b402aee05f69162ee3fa178381525fcc | metrics scrape |
| .../s16-v200c2-...-c320/bench/server.log | 1,026,396 | 2026-12-02 16:42 | 750b5bc9a4047e4558e63c4d8cdab808b4342ab568b67ab543646c29d07b13e3 | bench-side server log |
| .../s16-v200c2-...-c320/bench/aiperf_artifacts/profile_export.jsonl | 19,579,778 | 2026-12-02 17:02 | da931e76ed314e4d5e202e62272c6a84e20604a44ac5fc2dfeebb0572e763f60 | client records (unscored run) |
Also on NFS, not hashed (failed/stopped runs, context only): `runs/s16-v200cp-*` (60 MB + 46 MB, failed calib run) and
`runs/s16-v200m2-*` (5.3 MB + 1.3 MB, stopped torch-profiler rerun).
