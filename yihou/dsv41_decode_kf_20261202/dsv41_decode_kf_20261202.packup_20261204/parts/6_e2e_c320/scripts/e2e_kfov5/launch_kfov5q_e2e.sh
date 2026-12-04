#!/bin/bash
# launch_kfov5q_e2e.sh (12-04 06:0x) = launch_kfov5_e2e.sh with ab_overlay5q (namespace-sglang activation fix) for arm X2; nothing else changed.
# launch_kfov5_e2e.sh <job> <node_tag(<=6 chars)> <X|A> [conc=320] (2026-12-04, dsv41 decode KF e2e on crusoe)
# = packup scripts/nightly/launch_nt1s_yihou.sh (the native-nightly c320 control v226nq: same env, flags, router, client)
#   + the node-local model (SGL_MODEL) + arm X: overlay5 on the D engine ONLY via decode-only read-only mounts:
#     <KIT>/ab_overlay5 -> /kfov5, the built topk .so dir -> /kfov5_topk, zz_kfov5.pth -> D site-packages (activates overlay5
#     in every python process of D, incl. scheduler ranks spawned with a reduced env). Arm A: no extra mount. P / router untouched.
JOB=${1:?job}; TAGN=${2:?tag}; ARM=${3:?X|A}; K=${4:-320}
C=/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/chain; KS=/shared_nfs/yihou/dsv41_decode_kf/e2e_kfov5; R=/mnt/m2m_nobackup/yihou/dsv41_decode_kf
E="HSA_NO_SCRATCH_RECLAIM=1 HSA_ENABLE_QUEUE_FAULT_MESSAGE=1 SGLANG_ENGRAM_HOST_GTT=1 HSA_USERPTR_FOR_PAGED_MEM=0 SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank"
X="--routing-key-header x-smg-routing-key --sticky-fallback-policy round_robin --sticky-idle-secs 3600"
DV=""
if [ "$ARM" = X ]; then
  DV="$R/kit_t3/ab_overlay5q:/kfov5 $R/cache_t3/aiter_topk_main/jit:/kfov5_topk $R/e2e_kfov5/zz_kfov5.pth:/opt/venv/lib/python3.12/site-packages/zz_kfov5.pth"
  for p in $R/kit_t3/ab_overlay5q/sitecustomize.py $R/cache_t3/aiter_topk_main/jit/module_moe_topk_kfmain.so $R/e2e_kfov5/zz_kfov5.pth; do
    [ -f "$p" ] || { echo "missing $p"; exit 2; }; done
fi
cd $C && KS=$KS SGL_MODEL=$R/models/DeepSeek-V4.1-Flash PD_D_VOLS="$DV" IMG=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201 GEMD=gem_main_r10 \
  PD_RT_EXTRA="$X" P_ENV_ADD="$E" D_ENV_ADD="$E" DPOL=power_of_two MRD=1024 MEM=0.85 MEM_D=0.84 PPOL=sticky POINTS="$K" \
  setsid nohup bash $KS/go_cru_nightly_kfov5.sh "$JOB" "$TAGN" $K > $KS/launch_$TAGN.log 2>&1 < /dev/null &
sleep 3; echo "launched $TAGN arm $ARM $(date -u +%T)"
