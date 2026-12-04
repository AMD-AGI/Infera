# REPRODUCE: part 2 GEMM retune

All paths absolute. `PK` = this part dir:
`/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204/parts/2_gemm_tune`.
Scripts in `scripts/` are verbatim copies of what ran; they hard-code the original node paths
(`/mnt/m2m_nobackup/yihou/dsv41_decode_kf/...` node-local, `/shared_nfs/yihou/dsv41_decode_kf/...` crusoe NFS).
Deletion rule: the scripts delete nothing except `g3_sweep1.sh`, which `docker stop/rm`s our own container
`yihou-dsv41-gemmtune` only.

## 0. Prerequisites
- One crusoe MI355X node (8 GPUs) held via the machine-pool skill (Spur). Runtime dirs on node-local
  `/mnt/m2m_nobackup/yihou/...` (crusoe docker runtime dirs must not be on NFS).
- Image `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201`, check digest
  `sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d` (`docker image inspect -f '{{.Id}}'`).
- Model `DeepSeek-V4.1-Flash` at `/mnt/m2m_nobackup/yihou/dsv41_llying_repro/models/DeepSeek-V4.1-Flash` (node-local
  copy; source of the copy is outside this part, see part 1 / `yihou/dsv41_sglang_pd_20261127` packup).
- Engram overlay mounted by tool3 (`scripts/tool3/t3_env.sh` EXTRA_MOUNTS):
  `/shared_nfs/yihou/dsv41_vllm_pd_20261119/overlays/e2_engram_gtt_main/engram.py` (sha256 d7f00d1b0eb0...a8db).
- Stage on NFS (as during the run): `/shared_nfs/yihou/dsv41_decode_kf/gemm_tune_src/prep/` (= `inputs/` + `scripts/prep/` +
  `patches/tuning_kernels_w32x32.py.txt` laid out as `prep/{scripts,patches,tune_inputs}`) and
  `/shared_nfs/yihou/dsv41_decode_kf/gemm_tune_src/space_dsv41.py.patch` (= `patches/space_dsv41.py.patch`).
  These NFS copies still exist.
- tool3 kit on the node at `$KIT_DIR=/mnt/m2m_nobackup/yihou/dsv41_decode_kf/kit`, built by
  `bash $PK/../1_measure/scripts/measure_scripts/sync_kit_nt.sh <node> /mnt/m2m_nobackup/yihou/dsv41_decode_kf/kit` from
  `$PK/../1_measure/scripts/{common,tool3_nt,tool2_nt,presets}` (tool3 port belongs to part 1; `scripts/tool3/sync_kit_nt.sh`
  here is the same file, but run from this part it would not find the layout: it resolves the source as its parent dir); presets used: `scripts/tool3/{dsv41_nt_d.env,t3_nt_d.args}`;
  `$KIT_DIR/measure_scripts/run_grid_t3.sh` = `scripts/tool3/run_grid_t3.sh`. Baseline container `yihou-dsv41-inproc-nt`
  (arm A) created by the kit's `tool3_spec_step/scripts/create_container.sh` (copy in this packup:
  `$PK/../1_measure/scripts/tool3_nt/scripts/create_container.sh`) with `scripts/tool3/t3_env.sh` sourced.
- No secrets in any script. Access needed: crusoe ssh/Spur account (machine-pool skill), docker on the node.

## 1. Inputs (CPU only, already done in prep; re-run optional)
```bash
W=/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202
python3 -I $PK/scripts/prep/gemm_lookup_sim.py $W/prep/aiter_src /tmp/yihou_gemm_shapes.csv   # aiter 581579ab checkout (prep/fetch_aiter.sh)
python3 -I $PK/scripts/prep/gen_tune_inputs.py /tmp/yihou_gemm_shapes.csv /tmp/yihou_tune_inputs
```
(Usage lines from the script headers; the exact invocation used in prep was not logged. Outputs as run are in `inputs/`.)

## 2. Setup on the node (writable copies; never edit image files)
```bash
bash $PK/scripts/gemm_tune/g0_setup.sh   # copies family dir + kernels.py out of the image, appends W32X32 registration,
                                         # adds exact decode M bounds, starts container yihou-dsv41-gemmtune (GPUs 0-3)
bash $PK/scripts/gemm_tune/g0b.sh        # idempotent re-apply of the patch/bounds inside the container + chmod (fix for root-owned copies)
```

## 3. Before-table (installed/shipped tile per (N,K,M), verify_configs.py, 4 lanes)
```bash
bash $PK/scripts/gemm_tune/g1_before.sh  # writes before/before.lane{0..3}.txt; inputs l0-l3.txt (copies in results/nfs_node_v3200_final/before/)
```

## 4. Reduced search space + second container (GPUs 4-7), probe
```bash
bash $PK/scripts/gemm_tune/g2_ctr2.sh    # space.py copy + patches/space_dsv41.py.patch, mounted :ro; probe wo_b M144
```

## 5. Sweeps (two drivers)
```bash
bash $PK/scripts/gemm_tune/g3_sweep1.sh  # waits for before-table, recreates gemmtune with reduced space; wo_b, wq_b, down
bash $PK/scripts/gemm_tune/g3_sweep2.sh  # gemmtune2: gate_up, wqkv_a, draft wq_a
bash $PK/scripts/gemm_tune/g3_relaunch.sh  # what produced the final data: kills both drivers (by PID inside our containers)
                                           # and relaunches with priority Ms (verify 240..48, draft 200..40); runs-dir resumed
```
Sweeps install winners into the mounted copy `/w/tri_w32x32`. Logs: `sweep2_<N>x<K>.log` (copies in
`results/nfs_node_v3200_final/`), per-M final rounds `final_rounds/*.final.jsonl`.

## 6. Freeze tuned family + tool3 A/B (GPUs 0-3)
```bash
bash $PK/scripts/gemm_tune/g4_ab.sh        # cp tri_w32x32 -> tri_w32x32_final, sha256, container yihou-dsv41-inproc-tuned with
                                           # the tuned family mounted :ro; B in {8,16,32,40}, L=131072, PROF=0, A B then B A
bash $PK/scripts/gemm_tune/g5_after_ab.sh  # chained: profiled points B8 and B32 per arm (abPA/abPB)
```
Engagement check (as run): sha256 of `N=5120-K=8192.json` inside the tuned container == `tri_w32x32_final.sha256` entry
(`results/nfs_node_v3200_final/node_logs/ab.log` lines 2-3: 54b8e171...).

## 7. Tables
- `results/local/ab_table.md` (step p50 from `ab/t3ab*/steps_yihou.jsonl`, iterations 4..end) - the reduction script
  was not saved; gap.
- `results/local/sweep_table.md`, `results/local/vs_before.md` (best tuned vs shipped before-table) - generator not saved; gap.
- In-model kernel table: `python3 -I $PK/scripts/tool3/kernel_table.py ...` over `ab/t3abP*/profile/*.trace.json.gz`
  (invocation not logged).

## 8. Expected numbers
`results/ab_step_ms_p50.csv`: deltas within ~+-0.5% at B8-32, +1.03% at B40; `results/tuned_vs_shipped_tile.csv`:
1280x5120 1.46-2.34x, others mostly 0.94-1.09x.

## Not part of this step (present in the NFS gemm_tune dir, chained on the same node)
`results/nfs_node_v3200_final/g6_wsbase.sh, g6b_chunks.sh, g7_rerun_x1.sh, g8_cap.sh, g9_chain.sh` = tool2 shape export /
per-op baseline / call-site capture for the workset step (KF prep). Kept for completeness only.
