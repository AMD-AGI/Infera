# Reproduce part 5 (overlay5 tool3 A/B)

Prereqs: one crusoe MI355X node (8 GPU; GPUs 0-3 for tool3, GPU 4 for build/smoke), docker, the image below, the model
DeepSeek-V4.1-Flash (NFS /shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash, 476 GB, copy to node-local disk).
Runtime dirs must be node-local (/mnt/m2m_nobackup/yihou/...), never NFS (exit 139 otherwise). Credentials: crusoe/spur ssh
access only (no tokens needed by these scripts). K = this part dir.

Image: lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201 @ sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d

1. Stage (node): model copy + tool3 kit + ab_seq_v2.sh + aiter main source. See `scripts/node_n182/yihou_n182_stage.sh`
   (uses NFS /shared_nfs/yihou/dsv41_decode_kf/round2/kit_t3.tgz = `scripts/nfs_round2_kit/kit_t3.tgz`, forge_kit/kit/round2/ab_seq_v2.sh
   = `scripts/kit_round2/ab_seq_v2.sh`, refs/aiter_main @ 826369e9a).
   R=/mnt/m2m_nobackup/yihou/dsv41_decode_kf; KIT_DIR=$R/kit_t3, WORK_DIR=$R/work_t3, CACHE_DIR=$R/cache_t3.
2. Create the tool3 container (GPUs 0-3): `bash $KIT_DIR/sglang_inproc/tool3_spec_step/scripts/create_container.sh` (a copy of
   this script in the kit: K/../1_measure/scripts/tool3_nt/scripts/create_container.sh, md5 b9633303... = the copy inside kit_t3.tgz) with the env
   from `scripts/node_n182/yihou_n182_armA.sh` (CONTAINER=yihou-dsv41-t3n182, PINNED_DIGEST as above, GPUS=0,1,2,3, PIDHOST=0).
3. Stage the overlay into $KIT_DIR/ab_overlay5: copy `scripts/overlay5/` (needs sitecustomize.py, _ov_*.py, check_hits.py,
   smoke_*.py, root_r2/src, root_r2/rebuild_report.json). Optional re-derivation of root_r2/src from the Forge patches:
   `python3 -I scripts/overlay5/tools/rebuild_src.py $PK/parts/4_forge_r2/scripts/kit_core/stage $PK/parts/4_forge_r2/patches/patches <NEW out dir>`
   ($PK = the packup root, i.e. K/../..; patches also on NFS
   /shared_nfs/yihou/dsv41_decode_kf/forge_status_consolidated/final_r2_20261203/patches and, EXTERNAL,
   /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/forge/final_r2_20261203). Compare with `diff -r` to scripts/overlay5/root_r2/src.
4. Build topk (one-off container on GPU 4). build_topk_main.sh has 2 known bugs (notes.md N1, N2); what actually worked:
   - `scripts/node_n182/yihou_n182_topk2.sh`: seeds $DST/jit with copies of the image's /sgl-workspace/aiter/aiter/jit/*.so
     before running build_topk_main.sh (works around N1). The build completes; step 4 then fails falsely (N2, exit 6).
   - `scripts/node_n182/yihou_n182_topk3.sh`: redoes the step-4 PyInit check without `grep -q`, loads the .so via _ov_topk,
     runs smoke_topk_main.py. Expected: `PyInit symbols: 1`, `SHIM_LOAD_OK`, `SMOKE {"all_ids_exact": true, ...}`
     (reference output: results/node_logs/n182_topk_smoke.out).
   Output: $R/cache_t3/aiter_topk_main/jit/module_moe_topk_kfmain.so (mounted as /cache/... in the tool3 container; _ov_topk
   default path, or set KFOV_TOPK_SO).
5. Unit smoke + hit smoke: `scripts/node_n182/yihou_n182_ov5.sh` (smoke_kfov5.py on GPU 4) and `scripts/node_n182/yihou_n182_sm5.sh`
   (tool3 OSL 32 at B8/32/40 + check_hits.py). Expect check_hits ok=True, all 6 ops (reference: results/nfs_v3182_r5/absm5_*/check_hits.json).
6. A/B + LOO: `scripts/node_n182/yihou_n182_r5.sh` (16 runs, ~52 min, OVL=ab_overlay5). Each run: `ab_seq_v2.sh` sets
   `PYTHONPATH=/kit/ab_overlay5 KFOV_OPS=<arm> KFOV_REPORT=/out/iterations/<run>/kfov` for X arms, nothing for A.
   Check every `rc=` line and `aiter_imports: main=0` (reference: results/node_logs/n182_r5.log).
7. Table: `python3 scripts/t3_abc/ab_table.py $WORK_DIR/iterations r5` (copied from forge/t3_abc_20261203/ab_table.py). Its
   two table headers are byte-identical to results/nfs_v3182_r5/ab_table_r5.md, but the exact invocation forge2 used for r5 is
   not logged (GAP). Metric: per run median step ms (steps after the first 3) from the run's steps; per B/arm mean over runs.
8. Cleanup: remove only container yihou-dsv41-t3n182 and the literal node dir (see scripts/kit_round2/r2_clean.sh).
