#!/bin/bash
# go_cluster_a_nightly_calib (2026-12-02, dsv41 decode measure) = go_cluster_a_nightly.sh 878b710d + EXTRA_VOLS appended to PD_VOLS
# (read-only mounts of the calibrated rocprofiler build + hook into every engine; env only on D via D_ENV_ADD).
# go_np1d4 (10:40Z) = go_np1d3 dca... + PPOL (router prefill policy) via s3_pd_np1d4.sh/lib4.
# go_np1d13 (20:20Z) = go_np1d12 b67f5f26 + DPOL (router decode policy via lib5/np1d5); tag gets "p2" when DPOL=power_of_two.
# go_cluster_a_nightly (2026-12-01 11:50Z, user exp 1: native SGLang on the latest main nightly, same 2P1D p2d4 config) = go_cluster_a2p1d4nk (no vLLM-aligned kernels) + IMG env (default nightly rocm10-mi35x-20261201) passed as PD_IMG, PD_ROUTER_KIND=sglrouter (lib7; nightly has no sgl-model-gateway), Engram GTT overlay e2 rebased on main 5d521f0d2a (set E2=0 for a fully stock run), s3_pd_2p1d4_7.sh.
# go_cluster_a2p1d4nk (2026-12-01 07:50Z, user: kernel contribution A/B) = go_cluster_a2p1d4 d4d54aca WITHOUT the vLLM-aligned kernel work: no P7 KV-layout overlay/env (P and D), no P3/P4/P5 sparse-MLA prefill env, no MoE alignment (P EP back to 2 from the s3 args, shared-experts fusion back on, AITER MoE GU interleave default). Kept: same PD topology, HiCache 1.5, MEM/MRD, router, Engram GTT overlay e1 + HSA env (stability fixes, not vLLM kernels).
# go_cluster_a2p1d4 (2026-12-01 04:15Z) = go_npnd1 be704610 running s3_pd_2p1d4_6.sh (user main line 2P1D p2d4) on cluster A while cluster B is unavailable. Usage: go_cluster_a2p1d4.sh <job> <node_tag> <conc-for-sizing>; POINTS="a b c".
# go_npnd1 (2026-12-01 03:15Z) = go_np1d14 d400bbd1 + ND decode engines via s3_pd_npnd6.sh. Usage: go_npnd1.sh <job> <node_tag> <NP> <ND> [conc]; conc default 160 x (2 NP + 2 ND); tag NpMd.
# go_np1d14 (2026-12-01) = go_np1d13 26b7eeb3 + RTENV (router env via np1d6/lib6); tag gets "lr" when RTENV has least_requests.
# go_np1d12 (19:58Z) = go_np1d11 60dbb3cb + overlay e1_engram_gtt/engram.py mounted on all engines (inert unless SGLANG_ENGRAM_HOST_GTT=1).
# go_np1d11 (18:47Z) = go_np1d10 7a2199b5 with a shorter tag (lib tag limit 41 chars): policy ca/rr, mr suffix only if MRD set.
# go_np1d10 (18:45Z) = go_np1d9 8ccc3d95 + D_ENV_ADD (extra decode env).
# go_np1d9 (17:58Z) = go_np1d6 5bca1869 + MRD knob (D --max-running-requests, default CONC): bounds D req pool rows -> caps prealloc+transfer KV held under early allocation.
# go_np1d6 (12:10Z) = go_np1d5 + P7 overlay (vLLM KV layout, P and D: research/q20261130/kvfmt_decode/README.md s8) + SGLANG_DSV4_VLLM_KV_LAYOUT=1 on both roles.
# go_np1d5 (11:36Z) = go_np1d4 c39b3348 + P_ENV_ADD (extra prefill env, later -e wins).
# go_np1d3.sh = go_np1d2.sh (02066f3e) with D dp-lm-head kept (DSpark + DPA requires it: speculative_hook.py:697) and D mem MEM_D (default 0.90; D 0.90 OOMed with graph 320 in r26pc, graph 256 here); P mem MEM (0.92).
# NP1D, user 08:30Z: "2P1D of P2D2 + gmu 0.92", no GSM8K (ping/curl smoke only). Stack: P TP2 DPA2 x NP (SPF + HiCache 1.5, P EP1 +
# --disable-shared-experts-fusion + a4w4, P5 overlay = vLLM sparse-MLA kernel + fused epilogue, chunk 16,384/rank), D TP2 DPA2 on 6,7.
# Memory: P and D --mem-fraction-static ${MEM:-0.92}; D without dp-lm-head and D graph max bs ${GBS_D:-256} (D 0.90 OOM'd with graph 320
# + dp-lm-head in r26pc). Concurrency default 160 per GPU (vLLM 1P1D c640/4 GPUs): CONC = 160 x (2 NP + 2).
# Usage: go_np1d2.sh <job> <node_tag> [NP=2] [conc]
JOB=${1:?}; NODE=${2:?}; CONC=${3:?}
: "${NFS_ROOT:?}" "${NODE_SCRATCH:?}"; OWNER_TAG=${OWNER_TAG:-wiki-artifact}   # exported by env.sh via step2_profile_pd.sh
N=${NFS_ROOT}/dsv41_vllm_pd_20261119; S=$N/ws/scripts/sgl; C=$N/runs/chain; D=/sgl-workspace/sglang/python/sglang/srt
LT=${NODE_SCRATCH}/dsv41_sgl/triton_cache; M=${NODE_SCRATCH}/dsv41_ref_repro/models/DeepSeek-V4.1-Flash
IMG=${IMG:-lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201}; O=$N/overlays/p7_vllm_kvfmt_decode
OV=""; [ "${E2:-1}" = 1 ] && OV="$N/overlays/e2_engram_gtt_main/engram.py:$D/layers/engram.py"
mkdir -p ${NODE_SCRATCH}/dsv41_sgl "$LT"
bash $N/ref_repro/w/scripts/stage_model.sh > $C/stage-$NODE.log 2>&1 &
docker image inspect $IMG > /dev/null 2>&1 || docker pull $IMG > $C/pull-$NODE.log 2>&1; CI=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111; docker image inspect $CI > /dev/null 2>&1 || docker pull $CI >> $C/pull-$NODE.log 2>&1
wait; [ -f "$M/.complete" ] || { echo "$(date -u +%FT%TZ) go_np1d2: model not staged"; exit 1; }
[ -d $N/triton_cache_warm ] && cp -an $N/triton_cache_warm/. "$LT/" 2>/dev/null
PP=${PPOL:-cache_aware}; PP=${PP/cache_aware/ca}; PP=${PP/round_robin/rr}; [ "${DPOL:-round_robin}" = power_of_two ] && PP=${PP}p2; case "${RTENV:-}" in *least_requests*) PP=${PP}lr;; esac; T=s16-$NODE-2p1d4-$PP${MRD:+-mr$MRD}-m${MEM:-0.92}d${MEM_D:-0.90}; T=${T//_/}; T=${T//./}; R=$N/runs/$T; mkdir -p "$R"; echo "$(date -u +%FT%TZ) go_np1d2: $T conc $CONC"
( for i in $(seq 1 720); do docker ps --format '{{.Names}}' | grep -qx "${OWNER_TAG}-dsv41-$T-d0" && break; sleep 5; done
  while docker ps --format '{{.Names}}' | grep -qx "${OWNER_TAG}-dsv41-$T-d0"; do t=$(date -u +%s)
    for p in 6100 6300 6200; do curl -s -m 5 http://127.0.0.1:$p/metrics 2>/dev/null | grep -E '^sglang:(num_[a-z_]+reqs|per_stage_req_latency_seconds|queue_time_seconds|kv_transfer_[a-z_]+|token_usage|cache_hit|gen_throughput|hicache|prompt_tokens_total|cached_tokens_total|prealloc|pending_prealloc)' | sed "s/^/$t $p /" >> "$R/stages.txt"; done
    sleep 15; done ) > /dev/null 2>&1 &
# ALLOCATION_ID is a publication rename of the original scheduler job variable. Only the renamed reference
# copies in KIT/pd_chain_v200c2 read it; the original chain at Infera 626535bab reads the original name and
# then adds no allocation label.
PD_IMG="$IMG" PD_ROUTER_KIND=sglrouter PD_RT_PPOL=${PPOL:-cache_aware} PD_RT_DPOL=${DPOL:-power_of_two} PD_VOLS="$OV ${EXTRA_VOLS:-}" PD_HEALTH_TRIES=720 PD_P_SEF="" PD_GBS_D=${GBS_D:-256} PD_MR_D=${MRD:-$CONC} \
PD_TRITON_CACHE=$LT PD_GEM_DIR=$N/ws/${GEMD:-gem_main} PD_SGL10=1 PD_GEM=1 PD_BOUNDED_REPLAY=1 PD_PIDHOST=0 PD_PID_OFFSET_p1=15000 PD_PID_OFFSET_p2=45000 PD_PID_OFFSET_d0=30000 PD_PID_OFFSET_d1=60000 \
PD_MODE=fast PD_XFER=mooncake PD_IB=${IB:-ionic_2} PD_MC_DISABLE_HIP=1 ALLOCATION_ID=$JOB PD_POINTS="${POINTS:-$CONC}" PD_MR_P=512 \
PD_P_ENV="${P_ENV_ADD:-}" \
PD_D_ENV="SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000 ${D_ENV_ADD:-}" \
PD_P_EXTRA="--mem-fraction-static ${MEM:-0.92} --swa-prefix-tails 2048 --chunked-prefill-size 32768 --enable-hierarchical-cache --hicache-ratio 1.5" \
PD_D_EXTRA="--mem-fraction-static ${MEM_D:-0.90} --swa-prefix-tails 0" PD_RT_ENV="${RTENV:-}" bash $S/s3_pd_2p1d4_8.sh "$T" "$CONC"
wait; echo "$(date -u +%FT%TZ) go_np1d2: done"
