# Reproduce part 4 (Forge round 2)

`PART=<this dir>` = `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204/parts/4_forge_r2`.
Two levels: (A) re-use the result (apply patches, re-measure, tool3 A/B) - cheap; (B) re-run the 8 h campaigns - paid
agent time + a full node. Steps marked [node] run on a held crusoe MI355X node (machine-pool skill; start only on
"granted"); everything node-side lives under `/mnt/m2m_nobackup/yihou/...` (never NFS for runtime: exit 139).

## 0. Environment (pinned)
- Image `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201`, digest
  `sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d` (sglang 5d521f0d2a, aiter 581579ab,
  torch 2.11.0+rocm10.0.0, HIP 7.15.26333 per `results/r2_profile_redo/abprof2_b32_1_A/versions.json`).
- Node used: `crsuse2-m2m-v3-233` (8x MI355X), Spur job 380625. Repo: infera `dev/yihou/dsv41`; kit KIT_VERSION
  `02a3ff5f8` staged 2026-12-03T15:07:14Z (`scripts/kit_core/KIT_VERSION`).
- Model: `/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash` (copied node-local by the scripts).
- Forge: Hyperloom/KernelForge with KB option A (AKLR main 3e4ed98 + Hyperloom AKLR branch 7d51b4af,
  KB `harness/skills/kernel-optimization-book`), model `Claude-Opus-5.5[1m]` (phase.txt lines).
- Secrets (names only): Forge gateway env file `~/.yihou_forge.env` on the crusoe NFS home (mode 0600; variable names
  listed in `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_kf_20261120/dsv41_kf_20261120.packup_20261201/SECRETS.md`);
  crusoe SSH via `~/.claude/skills/machine-pool/scripts/spur_remote.sh`. Docker image is public.

## A1. Rebuild an engine base and apply a series (CPU is enough for apply)
```bash
cd $PART/scripts/kit_core
WSK_DEVICE=cpu python3 -P tests/test_kit_cpu.py          # kit self-test, expect "0 failure(s)"
# engine sources (stage/engine_<op>) + sealed workset (stage/ws_<op>) -> engine git repo with a baseline commit:
bash node/prep_engine.sh stage/engine_<op> <sealed ws dir> /mnt/m2m_nobackup/yihou/eng_<op> <op> <prepare_forge_workspace.py> <gate dB>
git -C /mnt/m2m_nobackup/yihou/eng_<op> rev-parse HEAD^{tree}         # must equal the base tree in patches/PATCHES.md
git -C /mnt/m2m_nobackup/yihou/eng_<op> am $PART/patches/patches/<op>/*.patch
```
Sealing (`build/make_ws.py seal <ws> --gate <dB> --anchor anchor.json`) happens on the node in `ctr_role.sh`; the round-2
gates were indexer 20.0, MoE 30.0, smla 25.0, mHC 28.402, GEMM 45.0 dB (STATUS.md / remeasure json `gate_db`).
[GAP] Not verified that a fresh seal reproduces the base trees (the tree includes the sealed workset). If it does not,
`git apply --3way` or the bundles (`patches/bundles/<op>.bundle`, exact base SHA) are the fallbacks; the HEAD source of
overlay commits is also in `results/t3_r2_ab/overlay4_src/` and NFS `forge_results.tgz` (LARGE_FILES.md).

## A2. [node] Sealed re-measure of a commit (what results/final_remeasure_r2.csv came from)
`scripts/nfs_node/yihou_ctr_final.sh` (= kit `wrapup/ctr_final.sh` lineage) ran in a one-off root container per op,
invoked by `scripts/nfs_node/yihou_r2_end_2300.sh` (function `fin`):
```bash
docker run --rm -i --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video -e IS_SANDBOX=1 \
  -e FR=$F -e NS=$NS -v $F:$F -v $NS:$NS -v $N/forge_status_campaigns:$N/forge_status_campaigns:ro --entrypoint bash \
  lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201 -s <op> <gpu> < yihou_ctr_final.sh > $NS/final_<op>.log
```
with F=/mnt/m2m_nobackup/yihou/dsv41_decode_kf/forge (needs `$F/runs/<op>/{engine,ws}` from the campaign),
NS=/shared_nfs/yihou/dsv41_decode_kf/forge_status_consolidated. Output: `$NS/remeasure_final/FINAL.log` + json.
Per-commit re-measures during the campaign were done by the `yihou-dsv41kf-remeasure` container (kit `node/ctr_role.sh`).

## A3. [node] tool3 decode-step A/B with overlay4 (results/t3_r2_ab)
Kit for tool3: `scripts/nfs_node/kit_t3.tgz` (NFS `round2/kit_t3.tgz`, sglang_inproc tool3 + ab_table.py + kernel_table.py).
```bash
R=/mnt/m2m_nobackup/yihou/dsv41_decode_kf
mkdir -p $R/kit_t3 && tar -xzf kit_t3.tgz -C $R/kit_t3 && cp $PART/scripts/kit_round2/ab_seq_v2.sh $R/kit_t3/
# overlay4 = sitecustomize + git-archived sources of the three commits:
mkdir -p $R/kit_t3/ab_overlay4 && cp $PART/scripts/ab_overlay4/*.py $R/kit_t3/ab_overlay4/ \
  && cp -r $PART/results/t3_r2_ab/overlay4_src $R/kit_t3/ab_overlay4/src
export KIT_DIR=$R/kit_t3 WORK_DIR=$R/work_t3 CACHE_DIR=$R/cache_t3 MODEL_DIR=$R/models/DeepSeek-V4.1-Flash \
  CONTAINER=yihou-dsv41-t3ab2 IMAGE=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201 \
  PINNED_DIGEST=sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d GPUS=0,1,2,3 PIDHOST=0 OVL=ab_overlay4
bash $KIT_DIR/sglang_inproc/tool3_spec_step/scripts/create_container.sh   # in-kit copy: $PART/../1_measure/scripts/tool3_nt/scripts/create_container.sh (md5 = the one in kit_t3.tgz)
cd $WORK_DIR && STOP_HHMM=2400 bash $KIT_DIR/ab_seq_v2.sh abr2 8:1:A 8:2:mhc,smla,gemm 32:1:A 32:2:mhc,smla,gemm \
  40:1:A 40:2:mhc,smla,gemm 32:3:mhc,smla,gemm 32:4:A
python3 $KIT_DIR/ab_table.py $WORK_DIR/iterations abr2 > ab_table_abr2.md
```
Point: `--tp-size 4 --ep-size 4 --enable-dp-attention --batch-size 4*B --max-running-requests 1024 --input-len 131072
--output-len 256 --accept-length 3.51 --warmup-steps 3 --synthetic-prefix-tail 2048` + preset `t3_nt_d.args`
(full command line in `results/r2_profile_redo/abprof2_b32_1_A/command.txt`). Hit counts: `kfov/kfov_<pid>.json`.
Verbatim end-of-round driver: `scripts/kit_round2/r2_end.sh` (byte-identical to the copy that ran, NFS `node/yihou_r2_end_2300.sh`).

## A4. [node] A-vs-C kernel profile (results/r2_profile_redo)
`scripts/kit_round2/r2_cprof_redo.sh 0,1,2,3 prof2` (run from a NODE-LOCAL copy). Needs
`$F/aiter_main` (= NFS `refs/aiter_main`, aiter main 826369e9a) and `$F/pyov_c` (flydsl 0.5.5, `pip install --target`)
with JIT modules prebuilt by `scripts/kit_round2/aiter_prebuild.py` (see `r2_node_t3prof.sh` step 2).
Check after the run: `redo.log` must show arm C `aiter_imports: main>0 image=0` (guard in ab_seq_v2.sh).
Tables: `kernel_table.py --steps 5 --top 80` over the 4 rank traces.

## B. [node] Re-run the round-2 campaigns (8 h, 5 GPUs + re-measure GPU + 2 burn GPUs)
1. Local: `cd $PART/scripts/kit_core && bash launch_all.sh 0 --dry-run` (prints all node commands). Note launch_all.sh
   stages the kit to NFS `forge_kit` - never re-stage while a node script runs from it (notes N1).
2. After "granted":
   `BEST_FROM=/shared_nfs/yihou/dsv41_decode_kf/forge_status_campaigns/final_20261203 REFS_DIR=/shared_nfs/yihou/dsv41_decode_kf/refs NS_R2=/shared_nfs/yihou/dsv41_decode_kf/forge_status_consolidated MAX_HOURS=8 KB_OPTION=A bash launch_all.sh <spur_job>`
   (BEST_FROM/REFS_DIR/KB/MAX_HOURS seen in `results/launch_logs_r2/launch_all_20261203T144932Z.log`; NS_R2 value is
   inferred from where the outputs landed [partly inferred]). The anchor overrides for GEMM/mHC were applied by hand on
   the node (`scripts/nfs_node/yihou_r2fix.sh`: seal with the round-1 gate, ANCHOR_OVERRIDE).
3. In parallel on the node: `cp scripts/kit_round2/r2_node_t3prof.sh $F/ && setsid nohup bash $F/r2_node_t3prof.sh &`
   (model copy, aiter main + flydsl, A-vs-C profile, then stages kfcap data from NFS `kfcap_v3121` and writes DONE so
   MoE/indexer start), `scripts/kit_round2/r2_brief_say.sh` (posts `research/round2_refs/<op>_FORGE_BRIEF.md` via
   forge-say after each baseline), `scripts/kit_round2/reap_rocprof.sh` (cron-like, kills hung rocprofv3 children).
4. End: `scripts/kit_round2/exit_stop.sh` (STOP_AT 2312) -> `r2_end.sh` -> `r2_clean.sh` (pack via
   `scripts/nfs_node/yihou_ctr_pack.sh`, literal-path node delete).
