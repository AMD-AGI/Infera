# REPRODUCE

Run from a16-19 (`/home/yihou/...` NFS) unless said otherwise. `W` = the workspace
`infera.dsv41/yihou/dsv41_kf_20261120`; in this pack-up the same scripts are under `scripts/kf/` (W/scripts) and
`scripts/pd/` (W/pd). Nodes come from the machine-pool skill (`pool.py request --cluster crusoe ...`); start work only on
"granted"; crusoe kills nodes idle 30 min, so keep GPUs busy (gpu-burn skill) and stage everything before the request.

## 0. Prerequisites
- crusoe login via ssh (`spur005`), machine-pool skill, image digest and model path from `environment.md`.
- Leader's AgentX venv + hf_home on crusoe NFS (`/shared_nfs/yihou/dsv41_vllm_pd_20261119/{venv-agentx,hf_home}`, RO).
- Forge credentials file `~/.yihou_forge.env` (0600) on crusoe; see environment.md §Secrets.

## 1. Build the profiler and stage the kit
```bash
bash $W/scripts/calib/node/kf_build.sh        # rocprofiler-sdk fork @ae7c95f4 built in the serving image (in_container_build.sh)
bash $W/scripts/stage_pd.sh                   # kit -> /perf_apps/yihou/dsv41_kf_20261120/pd
bash $W/scripts/stage_crusoe.sh               # pd/ + calib-build/ -> spur005:/shared_nfs/yihou/dsv41_kf_20261120
```
Smoke on one GPU: `scripts/calib/node/kf_smoke.sh`.

## 2. Profiles (unscored AgentX, calibrated profiler windows, AgentX stopped after the windows)
```bash
# prefill: Infera+vLLM PD 2P2D (prefill DP2 x2, decode DP2 x2), golden acceptance 3.51, decode graphs
bash $W/scripts/cru_launch_profile.sh <JOB> kfp-a2-2p2d-graph-golden-c768-$(date -u +%m%d%H%M) <STOP_BY_ISO> \
     NP=2 ND=2 CONC=768 GOLDEN=3.51 D_MODE=graph CALIB=1
# decode proxy: 4 colocated DP2 engines with the PD decode attention path (A_ENV default PSI=11 KV_DTYPE=fp8_ds_mla)
bash $W/scripts/cru_launch_profile.sh <JOB> kfp-b-agg4-proxy-graph-golden-c512-$(date -u +%m%d%H%M) <STOP_BY_ISO> \
     NA=4 NP=0 ND=0 CONC=512 GOLDEN=3.51 D_MODE=graph CALIB=1 WINDOW_AT_S=1200
bash $W/scripts/cru_watch.sh <JOB> <TAG>      # progress
```
Outputs: `/shared_nfs/yihou/dsv41_kf_20261120/pd/logs/<TAG>/calib/` (per-engine traces, step files, `mhc_shapes-<pid>.json`).

## 3. Tables
```bash
python3 $W/scripts/calib/analysis/vllm_table.py <TAG>/calib --out results/<tag>-table      # .md + .json per role
python3 $W/scripts/calib/analysis/stage_rollup.py results/<tag>-table.json --stages DECODE,SAMPLE_after_DECODE --exclude-comm
```
Then `results/hot_ops.md` is written by hand from the tables (cites them).

## 4. mHC workset
```bash
# real layer-20 hc weights: workset/build/hc_{attn,ffn}_L20.pt (2 MB each, not in this pack-up) are extracted from the
# checkpoint tensors layers.20.hc_{attn,ffn}_{fn,scale,base} + the matching norm weight
python3 $W/workset/build/make_workset.py $W/workset/mhc_ws4      # zero-copy baseline (build/baseline_zero_copy.py.txt)
python3 <infera>/agent_sys/examples/llm_e2e_performance_optimization/e2e-flow/assets/lib/forge_export.py \
        --workset $W/workset/mhc_ws4/items/codes                 # operators/*/run_forge.sh + scripts/forge_driver.py
rsync -a $W/workset/mhc_ws4/items/codes/ spur005:/shared_nfs/yihou/dsv41_kf_20261120/forge/ws/
# validation (ON the node, spur exec): correctness + performance of the baseline, 4 ops on GPUs 2-5
bash /shared_nfs/yihou/dsv41_kf_20261120/forge/cru_workset_run.sh <tag>
```

## 5. Forge campaigns (ON the node via spur exec; 4 GPUs, one campaign each)
```bash
F=/shared_nfs/yihou/dsv41_kf_20261120/forge     # holds hyperloom/ (AKLR branch 7d51b4af), aklr/ (main 766a200e), ws/
bash $F/cru_forge_launch.sh fresh 5.5 0:mhc_seam_mxfp8_decode 1:mhc_seam_mxfp8_prefill 2:mhc_seam_bf16_decode 3:mhc_seam_bf16_prefill
# after a lost node, on any crusoe node: auto = resume when run_state.json exists (only valid once the baseline was measured)
bash $F/cru_forge_launch.sh auto 5.5 <GPU:OP ...>
# keep the other GPUs busy (gpu-burn skill v2; crusoe needs a node-local scratch dir):
GPU_STRESS_SCRATCH_DIR=/mnt/m2m_nobackup/yihou/gpu-stress-scratch bash ~/.claude/skills/gpu-burn/scripts/gpuburn.sh crusoe:<JOB> start 4,5,6,7 --duration <s>
```
`prep_campaign.sh` builds `runs/<op>/engine` = git repo with `aiter/ops/mega_mhc.py` + the workset at
`engine/.infera_forge_workset` (mandatory, notes N3) + `.git/info/exclude` for `/forge_experiments/`.

## 6. Independent re-measure of a candidate (ON the node)
```bash
bash $F/cru_verify_impl.sh <tag> <gpu> <op>:<commit> [...]    # one op per tag (same-op specs overwrite each other)
```
Outputs `/shared_nfs/yihou/dsv41_kf_20261120/verify/<tag>/{c,p,g}-<op>-{base,cand}.json`; copies in `results/verify_*`.
