# ASSETS part 6 (where each important asset lives; second copy?)

W = /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202 (local workspace; untracked in git at packup).
PART = W/dsv41_decode_kf_20261202.packup_20261204/parts/6_e2e_c320. NFS = crusoe /shared_nfs.
A copy in PART is a second copy on the SAME local disk only.

| asset | lives now | second copy | flag |
|---|---|---|---|
| e2e kit scripts (launch_kfov5{,q}_e2e.sh, go_cru_nightly_kfov5.sh, s3_pd_*_kfov5.sh, zz_kfov5.pth, verify_kfov5.sh, dbg_d*.sh, dbg_args.nul) | W/e2e_kfov5/ and NFS /shared_nfs/yihou/dsv41_decode_kf/e2e_kfov5/ (md5-identical) | PART/scripts/e2e_kfov5/ | dbg_d4_kfov5q.sh is local only (+PART) |
| probe_find_spec.py, launch_k5{x,a,q}182.log, dbg_0536 / dbg_0541 / dbg4_0555 (server.log + kfov dumps) | NFS .../dsv41_decode_kf/e2e_kfov5/ only | PART/results/dbg_activation/ | was NFS single-copy before packup |
| ab_overlay5q/sitecustomize.py (the X2 activation fix, md5 0888e31fb4469ab05a90a63ad860feb1) | W/forge/ab_overlay5q/sitecustomize.py ONLY; node copy kit_t3/ab_overlay5q deleted at node cleanup; not found on NFS | PART/scripts/overlay5q/sitecustomize.py | SINGLE-COPY (local disk): push to NFS / git |
| ab_overlay5 tree used by X1/X2 (shims, root_r2 Forge sources) | W/forge/ab_overlay5 (513 MB incl. ref/ clones); NFS /shared_nfs/yihou/dsv41_decode_kf/round2/ab_overlay5_stage (1.5 MB; sitecustomize md5 34b74ba5... = local); NFS round2/ab_overlay5p | - | owned by the overlay part of this packup |
| built top-k module_moe_topk_kfmain.so (D mount /kfov5_topk) | deleted with node v3-182 cleanup; no copy found under /shared_nfs/yihou/dsv41_decode_kf | none | LOST: rebuild with PART/../5_overlay5_ab/scripts/overlay5/build_topk_main.sh via node_n182/yihou_n182_topk2.sh + topk3.sh (PART/../5_overlay5_ab/source_docs/BUILD_NOTE_topk.md, overlay5/topk_main_manifest.sha256) |
| node-local model copy /mnt/m2m_nobackup/yihou/dsv41_decode_kf/models/DeepSeek-V4.1-Flash | deleted at cleanup | model source per base packup environment.md | re-stage |
| run dirs s16-k5{x,a,q}182-* (engine logs, D kfov dumps, aiperf, stages) | NFS /shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/ only | small files in PART/results/runs/; large ones listed in LARGE_FILES.md with sha256 | large files: NFS single-copy |
| ledger rows k5[axq]182 | NFS .../dsv41_vllm_pd_20261119/results/ledger.csv | PART/results/ledger_k5_v3182.csv | - |
| node tools (decode_steps*.py, ixr*.py, yihou_acttest.*, n182_dbg2/3.log, n182_e2e.log, ab_table_r5.md) | NFS .../dsv41_decode_kf/node/ only | PART/scripts/node_tools/ | was NFS single-copy |
| D step-bin numbers | original only in W/mission.md text; regenerated PART/results/decode_steps_regen_20261204.txt (+ e2e_step_bins_v3182.md) | regenerable from the NFS D logs | - |
| base launch chain (launch_nt1s_yihou.sh, go_cru_nightly.sh, s3_pd_2p1d4_8.sh, s3_pd_lib8.sh) | 12-01 packup scripts/nightly (local); NFS runs/chain + ws/scripts/sgl | PART/scripts/nightly_base/ | - |
| run_point.sh, cru_env.sh | NFS /shared_nfs/yihou/dsv41_vllm_pd_20261119/ws/scripts/kit/; 12-01 packup scripts/kit/ (sha256 identical, 12-04) | PART/scripts/nightly_base/{run_point.sh,cru_env.sh} | - |
| GEM allocator ws/gem_main_r10 (libhip_gem_alloc.so sha256 6caaba89..., overlay/new/{conn.py,utils.py}) | NFS /shared_nfs/yihou/dsv41_vllm_pd_20261119/ws/gem_main_r10/ | sources: PART/scripts/nightly_base/gem_main_r10_src/ (from 12-01 packup patches/hip_gem_alloc + overlays_nightly/g2_gem_main/merged; .py byte-identical) | built .so: NFS single-copy (rebuildable from the .c) |
| overlays/e2_engram_gtt_main/engram.py, triton_cache_warm | NFS /shared_nfs/yihou/dsv41_vllm_pd_20261119/ (verified present 12-04) | not copied here | external dependency |
| AKLR 12-02: RESULT.md, PLAN.md, scripts, admit patch, results n633a{k,b} | W/aklr_e2e/; openai NFS /perf_apps/yihou/dsv41_aklr_e2e_20261202/ (scripts + wheel per MD5SUMS_staged.txt; not re-checked) | PART/results/aklr_e2e/, PART/scripts/aklr_e2e/, PART/patches/ | aklr_trace_p0/p1 local only (LARGE_FILES.md) |
| AKLR wheel + aklr_src (7ce3f94 + patch) | W/aklr_e2e/wheel, W/aklr_e2e/aklr_src | openai NFS wheel (not re-checked) | - |
