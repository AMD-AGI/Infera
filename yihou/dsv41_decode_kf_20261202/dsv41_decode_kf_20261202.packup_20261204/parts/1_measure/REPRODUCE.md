# REPRODUCE: part 1 "measure"

`$P` = this part directory. All node work ran on crusoe `crsuse2-m2m-v3-200` (8x MI355X) inside a Spur job, through
`~/.claude/skills/machine-pool/scripts/spur_remote.sh 'spur exec <JOB> -- bash -c "..."'` (or `scripts/node/run_on_node.sh`).
Rules that applied: docker containers only, names `yihou-dsv41-*`; node runtime dirs on `/mnt/m2m_nobackup/yihou/...` (not NFS);
`--pid=host` is denied on crusoe (PIDHOST=0); never replace a script on NFS while it runs (copy under a new name).
Secrets/credentials needed (values not packed): crusoe Spur/ssh access (`spur005` / `spur_remote.sh` with your ssh config),
Docker Hub pull of the public `lmsysorg/sglang-rocm` image, GitHub read access to `jiejingzhangamd/rocm-systems` (fork build).

## 0. Inputs
- Image `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` (digest sha256:324984b5...971d) pulled on the node.
- Model staged to node disk: `bash /shared_nfs/yihou/dsv41_vllm_pd_20261119/llying_repro/w/scripts/stage_model.sh`
  (copy in this part: `$P/scripts/nfs_chain/stage_model.sh`, sha256 fb73a6fa..., byte-identical to the NFS file 2026-12-04)
  (source `/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash` -> `/mnt/m2m_nobackup/yihou/dsv41_llying_repro/models/DeepSeek-V4.1-Flash`;
  `go_cru_nightly.sh` runs it too).
- Engram overlay `$P/patches/engram_gtt_overlay/engram.py` (= NFS `/shared_nfs/yihou/dsv41_vllm_pd_20261119/overlays/e2_engram_gtt_main/engram.py`).

## 1. tool3 / tool2 kit (in-process tools, ported to 5d521f0d2a)
Sources: `$P/scripts/{tool3_nt,tool2_nt,common,presets}` (identical to workspace `measure/` and NFS
`/shared_nfs/yihou/dsv41_decode_kf/measure_src/`, md5-checked 2026-12-04). Port = `$P/patches/*.diff` over the originals at
infera `02a3ff5f8` (`yihou/inproc_bench_20261125/...`).
```bash
# a) build the node kit layout (KIT/{common,sglang_inproc/{tool3_spec_step,tool2_perop,presets}}); the script expects the
#    measure/ layout: tool3_nt/ tool2_nt/ common/ presets/ next to scripts/. $P/scripts/ already has that layout, so the
#    packed copy works as-is (it resolves M = $P/scripts):
bash $P/scripts/measure_scripts/sync_kit_nt.sh <node> /mnt/m2m_nobackup/yihou/dsv41_decode_kf/kit
#    The script pushes with ssh + rsync to <node>. On crusoe (no direct ssh to the node) stage via NFS + `spur exec` instead,
#    as the 12-02 run did. External original (scratch workspace):
#    /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/measure/scripts/sync_kit_nt.sh
# b) on the node: env + container (GPUs 0-3)
source $P/scripts/node/t3_env.sh          # KIT_DIR WORK_DIR CACHE_DIR CONTAINER=yihou-dsv41-inproc-nt MODEL_DIR IMAGE PINNED_DIGEST PIDHOST=0 EXTRA_MOUNTS(engram overlay)
GPUS=0,1,2,3 bash $KIT_DIR/sglang_inproc/tool3_spec_step/scripts/create_container.sh
```

## 2. tool3 parity + grid (step time + per-kernel families)
```bash
# grid (15 points, one profiled run each; step time from unprofiled steps): node log results/node_v3200_final/node_logs/grid_g.log
bash $P/scripts/measure_scripts/run_grid_t3.sh "8 16 24 32 40" "32768 131072 307200" g
#   -> $WORK_DIR/iterations/t3g_b<B>_l<L/1024>k/{result_yihou.json,steps_yihou.jsonl,kernel_table.*,profile/}
# parity point used tag p (t3p_b32_l128k); smoke t3s4_b8_l8k.
# family tables: $P/scripts/measure_scripts/kernel_table.py --steps 5 [--family-map FILE] --json OUT TRACE...
```
L values: input_len 32768 / 131072 / 307200 (from `results/t3/<pt>/config_yihou.json`). Compare `results/t3_grid_steptime.md`.

## 3. tool2 per-op roll-up and shape export
```bash
bash $P/scripts/measure_scripts/run_t2_grid.sh t2m4_l4k 4096 "32 64 96 128 160" --disable-radix-cache --max-running-requests 1024
#   argv recorded in results/node_v3200_final/t2/t2m4_l4k/command.json; reports results/t2/t2m4_l4k/*.md
# workset baseline (all graph buckets, REPS 20): runs t2wsc1-4_l4k (results/node_v3200_final/t2/, summary results/ws_baseline/)
# shape export: t2x_l4k (B 1-14) + t2xr1-5_l4k (B 16-40) -> aklr_export/rank*/calls.*.jsonl (t2x_l4k exit=1 after EXPORT_DONE)
# Triton call-site capture: $P/scripts/capture/sitecustomize.py -> results/node_v3200_final/t2/cap_l4k/
```
The exact command lines of t2wsc*, t2x*, cap runs were not saved beyond their `command.json`/`launch_status.json` (where present)
and node_logs/*.log. GAP: no wrapper script for those runs survives in measure/.

## 4. E2E baseline reproduction v200mp (no profiler; c320 AgentX, 2P1D)
```bash
# on the node host (job 377723 was used); writes /shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-<tag>-2p1d4-stickyp2-mr1024-m085d084[-c320]
bash $P/scripts/nfs_chain/launch_nt1s_prof_yihou.sh <JOB> <tag<=6>      # = launch_nt1s_yihou.sh (v226nq) + D env SGLANG_TORCH_PROFILER_DIR=/tmp/prof (inert)
# it cd's to /shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/chain and runs go_cru_nightly.sh (md5 878b710d..., copy in
# $P/scripts/nfs_chain/) -> /shared_nfs/yihou/dsv41_vllm_pd_20261119/ws/scripts/sgl/s3_pd_2p1d4_8.sh + s3_pd_lib8.sh
# (copies of both as they ran: $P/results/e2e_runs_nfs/v200mp/<run>/).
# D step time per running bin from the D log:
python3 -I $P/scripts/measure_scripts/dlog_steptime.py <run>/d0/server.log --running 21 40 --since '2026-12-02 14:13:00' --until '2026-12-02 14:33:00'
```
Compare: ledger `results/e2e_runs_nfs/ledger_v200mp_v226nq.csv`, `results/e2e_v200mp/steptime_bins.txt`.
(The torch-profiler window of v200mp was missed; `scripts/node/auto_dprof.sh` / `d_profile.sh` were the trigger scripts; the
profile was then superseded by the calibrated profiler, user decision 12-02 ~15:00Z.)

## 5. Calibrated rocprofiler e2e profile v200c2
```bash
# 5a. host with GitHub: clone + pack the fork source (branch diag/rocm72-capture-node-map-v35 -> ae7c95f4aa81...)
git clone --filter=blob:none --no-checkout https://github.com/jiejingzhangamd/rocm-systems <kitdir>/repo
R=<kitdir> bash $P/scripts/calibprof/prep_source.sh       # -> stage/rocprof-sdk-src.tar.gz (sha256 cf0f8e17...af61) + cmake/ninja wheels
# 5b. stage the kit (without repo/) to /shared_nfs/yihou/dsv41_decode_kf/calib_profiler (= env.sh CP)
# 5c. node: build (GPU-less container) + 1-GPU smoke (window + capture probes must PASS)
bash /shared_nfs/yihou/dsv41_decode_kf/calib_profiler/node/step0_build.sh <jobs>   # BUILD_OK sha256s in results/calib_v200c2/BUILD_OK
bash /shared_nfs/yihou/dsv41_decode_kf/calib_profiler/node/step1_smoke.sh 7        # results/calib_v200c2/smoke/
# 5d. profile: D engine only, .pth hook, window of 20 VERIFY forwards per rank at scored minute >= 3 and min D running >= 20
setsid nohup bash /shared_nfs/yihou/dsv41_decode_kf/calib_profiler/node/step2_profile_pd.sh <JOB> <tag<=6> 320 20 3 > <driver.log> 2>&1 &
#   v200c2 used tag v200c2 (job 377723); driver log = results/calib_v200c2/driver.log; traces -> node
#   /mnt/m2m_nobackup/yihou/dsv41_sgl/<TAG>/d0/tmp/calib/{trace,steps,calib}-<pid>.*  (copied by scripts/node/checkpoint_copy.sh)
# 5e. tables (CPU)
python3 -I $P/scripts/calibprof/analysis/calib_table.py <trace_dir> --out <dir>      # table.md/json
python3 -I $P/scripts/calibprof/analysis/calib_summary.py ...                          # summary.json (gates)
```
Pre-client gate (mandatory after the v200cp failure): every D rank has `calib-<pid>.log` and the trigger dir is writable.
Exact args of the v200c2 step2 call are not logged; `<JOB> v200c2` with defaults `320 20 3` is consistent with driver.log
(THR 20, scored_min >= 3) - inferred, not recorded. The family re-map of calib tables used `scripts/measure_scripts/kernel_table.py` rules
(calib_families.md); the exact invocation is not recorded.

## 6. Checkpoint
`bash $P/scripts/node/checkpoint_copy.sh` (on the node) copied node-local results to `/shared_nfs/yihou/dsv41_decode_kf/node_v3200_final/` (copies only).
