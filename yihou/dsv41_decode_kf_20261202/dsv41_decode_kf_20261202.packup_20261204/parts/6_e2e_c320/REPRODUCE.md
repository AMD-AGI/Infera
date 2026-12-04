# REPRODUCE part 6 (c320 AgentX e2e)

Paths: PART = this directory. Crusoe NFS N = /shared_nfs/yihou/dsv41_vllm_pd_20261119, KF = /shared_nfs/yihou/dsv41_decode_kf.
Node-local root on the GPU node R = /mnt/m2m_nobackup/yihou/dsv41_decode_kf (crusoe: runtime dirs must NOT be on NFS).
Secrets: none read by these scripts. Needed access: crusoe spur login + a held 8-GPU MI355X node via the machine pool;
Docker Hub anonymous pull of the image. (AKLR 12-02 part: openai cluster ssh via the pool grant.)

## B. 12-04 KF overlay e2e on crusoe (the main result)

### B0. Prerequisites (on NFS; verified present 2026-12-04)
- Base chain: $N/runs/chain (cwd of the launcher), $N/ws/scripts/sgl, $N/ws/scripts/kit/{run_point.sh,cru_env.sh}
  (copies: PART/scripts/nightly_base/{run_point.sh,cru_env.sh}; sha256 80f1b822... / a590e6a7..., byte-identical to the NFS
  files and to the 12-01 packup scripts/kit/, checked 2026-12-04),
  $N/ws/gem_main_r10 (libhip_gem_alloc.so + overlay/new/{conn.py,utils.py}; the built .so is NFS-only; source + hashes:
  PART/scripts/nightly_base/gem_main_r10_src/SOURCE.md), $N/overlays/e2_engram_gtt_main/engram.py, client venv/dataset per
  cru_env.sh (KIT_VENV_CTR, KIT_IX; dataset semianalysis_cc_traces_weka_062126; full client list: ../../environment.md
  "Client side"). Copies of the base launch chain: PART/scripts/nightly_base/ (from the 12-01 packup, REPRODUCE Part C3).
- e2e kit: $KF/e2e_kfov5/{launch_kfov5_e2e.sh, launch_kfov5q_e2e.sh, go_cru_nightly_kfov5.sh, s3_pd_2p1d4_8_kfov5.sh,
  s3_pd_lib8_kfov5.sh, zz_kfov5.pth, verify_kfov5.sh} (= PART/scripts/e2e_kfov5/, md5-identical; dbg_d4_kfov5q.sh exists
  only locally + here).

### B1. Stage node-local inputs (all deleted at the end of the 12-04 round; rebuild them)
1. Model: copy DeepSeek-V4.1-Flash (48 safetensors) to $R/models/DeepSeek-V4.1-Flash (the launcher checks the count).
2. X kit: $R/kit_t3/ab_overlay5q = the ab_overlay5 tree (in this kit: PART/../5_overlay5_ab/scripts/overlay5/, which includes
   root_r2/ with the Forge round-2 sources; or NFS $KF/round2/ab_overlay5_stage; external original
   /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/forge/ab_overlay5) with sitecustomize.py replaced by
   PART/scripts/overlay5q/sitecustomize.py. For a reproduction of X1 use the unmodified ab_overlay5 at $R/kit_t3/ab_overlay5.
3. Top-k .so: build $R/cache_t3/aiter_topk_main/jit/module_moe_topk_kfmain.so inside the image with
   PART/../5_overlay5_ab/scripts/overlay5/build_topk_main.sh (aiter main 826369e9a sources; steps in
   PART/../5_overlay5_ab/source_docs/BUILD_NOTE_topk.md; manifest overlay5/topk_main_manifest.sha256). Use the node wrappers
   PART/../5_overlay5_ab/scripts/node_n182/yihou_n182_topk2.sh + yihou_n182_topk3.sh (they carry the workarounds of
   ../../notes.md T13); the bare build_topk_main.sh fails.
4. $R/e2e_kfov5/zz_kfov5.pth = PART/scripts/e2e_kfov5/zz_kfov5.pth (sets KFOV_OPS=moe,indexer,smla,mhc,gemm,topk,
   KFOV_REPORT=/yihou/run/kfov, KFOV_TOPK_SO, and puts /kfov5 first on sys.path in every python process of D).

### B2. Runs (one at a time; each took 43-48 min on 12-04 (launch -> "stopped"), incl. ~8 min engine startup and the 1200 s scored window)
```
cd $N/runs/chain
bash $KF/e2e_kfov5/launch_kfov5_e2e.sh  <spur_job> k5a182 A 320   # A native      -> run tag s16-k5a182-2p1d4-stickyp2-mr1024-m085d084
bash $KF/e2e_kfov5/launch_kfov5q_e2e.sh <spur_job> k5q182 X 320   # X2 overlay5q  -> s16-k5q182-...
# (historic X1, bug reproduction only: launch_kfov5_e2e.sh <job> k5x182 X 320)
```
Wait for "go_np1d2: done" in $KF/e2e_kfov5/launch_<tag>.log before the next run (PART/results/dbg_activation/launch_*.log).

### B3. Activation check (mandatory before trusting an X result)
- During the run: `bash PART/scripts/e2e_kfov5/verify_kfov5.sh s16-<tag>-2p1d4-stickyp2-mr1024-m085d084` on the node: D scheduler ranks must map
  module_moe_topk_kfmain; P none.
- After: $N/runs/<tag>/d0/kfov/kfov_state_<pid>.json must show done=[1] and non-zero overlay hits in the 4 rank processes:
  `python3 PART/scripts/kfov_hits_summary.py $N/runs/<tag>/d0/kfov` (expected shape: PART/results/k5q182_kfov_hits_summary.md).
- Optional D-only debug bring-up: PART/scripts/e2e_kfov5/dbg_d4_kfov5q.sh (argv in dbg_args.nul; port 7200; stops
  yihou-gpu-stress-* burn containers first).

### B4. Numbers
```
python3 PART/scripts/node_tools/decode_steps_b20.py $N/runs/s16-k5a182-2p1d4-stickyp2-mr1024-m085d084 $N/runs/s16-k5q182-2p1d4-stickyp2-mr1024-m085d084
python3 PART/scripts/summarize_e2e.py <dir holding the copied run dirs>       # or node_tools/ixr2.py k5a182 k5q182 on NFS
```
Expected (measured 12-04, single runs): step median 32.95 (A) vs 29.53 ms (X2); tok/s/GPU 188,194.2 vs 192,909.4;
ITL p50 9.93 vs 8.68 ms. Ledger rows: $N/results/ledger.csv (grep k5[axq]182);
local copy: PART/results/ledger_k5_v3182.csv.
Release the node as soon as s3.log says "stopped"; clean node-local yihou paths by literal name.

## A. 12-02 AKLR e2e on openai (null result; reproduce only if AKLR is revisited)
Steps and commands: PART/results/aklr_e2e/PLAN.md sections 3-4 and RESULT.md. Scripts: PART/scripts/aklr_e2e/
(`launch_oai_aklr_yihou.sh <tag> <aklr 0|1> 320` -> go_oai_aklr.sh -> s3_pd_2p1d4_8a.sh/s3_pd_lib8a.sh; aklr_check.sh;
decode_steps.py; compare.py). Wheel (EXTERNAL, 15.4 MB, not copied, LARGE_FILES.md):
/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/aklr_e2e/wheel/aklr-0.1.dev0+g7ce3f94.yihou-py3-none-any.whl,
built from (EXTERNAL) /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/aklr_e2e/aklr_src (AKLR 7ce3f94 + PART/patches/aklr_admit_targets.patch). Env (AKLR arm): AKLR_SGLANG_PLUGIN=1
AKLR_TRACE=all AKLR_KERNEL_CACHE_DIR=/cache/aklr AKLR_SGLANG_ADMIT_TARGETS=<3 portable targets>.
Runs: /perf_apps/yihou/dsv41_vllm_pd_20261119/runs/s16-n633a{k,b}-2p1d4-stickyp2-mr1024-m085d084(-c320) on openai.
