# ASSETS (part 1 measure): where each lives on 2026-12-04, and copies

L = workstation `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/` (workspace, UNTRACKED in git at 02a3ff5f8).
N = crusoe NFS `/shared_nfs/yihou/dsv41_decode_kf/`. K = this packup part (same workstation disk as L, so NOT an independent copy).
v3-200 node-local dirs (`/mnt/m2m_nobackup/yihou/dsv41_decode_kf`, `/mnt/m2m_nobackup/yihou/dsv41_sgl/s16-v200*`) were cleaned
when job 377723 was released (mission 19:10-19:15Z) - anything not copied before that is gone (e.g. the fork BUILD dir; only
its two sha256 lines survive in results/calib_v200c2/BUILD_OK).

| asset | L | N | K | independent copies | flag |
|---|---|---|---|---|---|
| ported tool3/tool2/common/capture/presets/e2e/scripts sources | measure/{tool3_nt,tool2_nt,common,capture,presets,e2e,scripts} | measure_src/ (md5-identical) | scripts/ | 2 (L, N) | ok |
| original tools (pre-port) | git-tracked infera 02a3ff5f8 yihou/inproc_bench_20261125/ | - | patches/ diffs | git | ok |
| port record PORTING.md | measure/PORTING.md | not found on N | results/PORTING.md | 1 | SINGLE-COPY (disk) |
| HOT_OPS.md (top-op selection) | measure/HOT_OPS.md | not found on N | results/HOT_OPS.md | 1 | SINGLE-COPY (disk) |
| decode_op_shapes.md | research/decode_op_shapes.md | not found on N | results/ | 1 | SINGLE-COPY (disk) |
| t3_grid_steptime.md / t3_grid_families.md / t2_perop_l4k.md | measure/results/ | not found on N | results/ | 1 | SINGLE-COPY (disk) |
| tool3 grid point dirs (17) | measure/results/t3/ | results_t3/ | results/t3/ | 2 | ok |
| tool2 t2m4_l4k reports | measure/results/t2/ | results_t2/, node_v3200_final/t2/ | results/t2/ | 2 | ok |
| calib_v200c2 raw tables/summary/smoke/steps/driver | measure/results/calib_v200c2/ | results_calib/v200c2/ | results/calib_v200c2/ | 2 | ok |
| calib_v200c2 derived: calib_families.md, calib_top_kernels.md, aiter_shapes_summary.md | measure/results/calib_v200c2/ | absent from results_calib/v200c2 (checked) | results/calib_v200c2/ | 1 | SINGLE-COPY (disk) |
| calib raw traces trace-3132{6..9}.json (4 x ~76 MB) | - | node_v3200_final/calib_traces/ | LARGE_FILES.md | 1 | SINGLE-COPY (NFS only) |
| node_v3200_final (t2 ws/export/cap, gemm_tune, node_logs, calib steps/logs) | measure/results/node_v3200_final (12 MB, no traces) | node_v3200_final (303 MB) | results/node_v3200_final | 2 for small files | ok |
| ws_baseline (per-call baseline csv/md) | measure/ws_baseline/ | not found under N to depth 6 (checked by file name) | results/ws_baseline/ | 1 | SINGLE-COPY (disk) |
| e2e_v200mp summary (inferencex_result, steptime_bins, s3.log) | measure/results/e2e_v200mp/ | runs/s16-v200mp-* (dsv41_vllm_pd_20261119) | results/e2e_v200mp + e2e_runs_nfs/v200mp | 2 | ok |
| v200mp/v200c2 raw logs, aiperf exports, stages | - | /shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-v200{mp,c2}-* | small ones in results/e2e_runs_nfs/; rest LARGE_FILES.md | 1 for the large ones | SINGLE-COPY (NFS only) |
| ledger lines v200mp/v226nq | - | /shared_nfs/yihou/dsv41_vllm_pd_20261119/results/ledger.csv | results/e2e_runs_nfs/ledger_v200mp_v226nq.csv | 2 | ok |
| calibprof kit (hook, hook_pth, node scripts, analysis, config) | measure/calibprof/ | calib_profiler/ (md5-identical) | scripts/calibprof/ | 2 | ok |
| fork source tarball + wheels | measure/calibprof/stage/ | calib_profiler/stage/ | LARGE_FILES.md | 2 (+ GitHub fork) | ok |
| fork clone | measure/calibprof/repo (613 MB) | - | - | GitHub | ok (re-clonable) |
| launch chain go_cru_nightly.sh / launch_nt1s_*.sh / s3_pd_2p1d4_8.sh / s3_pd_lib8.sh | - | /shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/chain + ws/scripts/sgl + run dirs | scripts/nfs_chain, results/e2e_runs_nfs | 2 (also SGLang-PD packup scripts/nightly) | ok |
| Engram overlay engram.py | - | /shared_nfs/yihou/dsv41_vllm_pd_20261119/overlays/e2_engram_gtt_main/ | patches/engram_gtt_overlay/ | 3 (also SGLang-PD packup overlays_nightly) | ok |
| GEM allocator gem_main_r10 (libhip_gem_alloc.so) | - | /shared_nfs/yihou/dsv41_vllm_pd_20261119/ws/gem_main_r10/ | - | not checked | context (other packup) |
| model weights | - | /shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash | - | shared storage | ok |
Single-copy items on the workstation disk are protected only once this packup is committed or pushed to NFS (not done here: NFS was read-only for this task).
