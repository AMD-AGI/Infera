#!/bin/bash
# go_oai_aklr (2026-12-02, aklr-e2e) = go_oai_nightly 6b2c9ebc with S=$A/scripts (s3_pd_2p1d4_8a + lib8a), AKLR=1 -> mount $A/wheel at /aklr_whl and pip-install the AKLR wheel in every engine before launch_server (PD_PRE); CHECK=<script> runs after the smoke.
# go_oai_nightly (2026-12-01 14:15Z) = go_oai_nightlyk WITHOUT the vLLM-aligned kernels (native nightly arm, as crusoe go_cru_nightly.sh): overlays only e2 Engram GTT, shared-experts fusion default, no SGLANG_DSV4_* / MoE-alignment env, P EP from the s3 args. GEMD env picks the GEM dir (gem_main_r10 for rocm10).
# go_oai_nightlyk (2026-12-01 14:05Z, user exp 2/3 on openai) = go_oai2 + nightly v1.0.0-rocm724-mi35x-20261201 (IMG env, PD_IMG), overlays p8_vllm_on_main + e2 Engram GTT, ws/gem_main AMD_GEM, PD_SGL10=1, sgl-router (PD_ROUTER_KIND=sglrouter), s3_pd_2p1d4_8.sh, DPOL default power_of_two; client image 11-11 pulled too.
# go_oai2 (2026-12-01 04:05Z) = go_oai1 83bc07bc + stage the model from /perf_apps/data/models/DeepSeek-V4.1-Flash to local /data when missing (openai requeues land on new nodes); pulls the image when missing.
# go_oai1 (2026-12-01 04:00Z) = chain go_npnd1.sh be704610 ported to the openai cluster for the user's main line "2P1D p2d4":
# s3_pd_2p1d4_6.sh (P0 0,1 / P1 2,3 TP2 DPA2; D0 4-7 TP4 DPA4). Paths: /perf_apps/yihou (NFS, mounted by docker), /data/yihou (local).
# openai allows --pid host -> PD_PIDHOST=1. Same overlays/env as go_npnd1 (P5+P7, e1 Engram GTT via P/D_ENV_ADD, HiCache ratio 1.5).
# Usage (on the node): go_oai1.sh <node_tag> <conc-for-sizing> ; POINTS="a b c" measures several points on one service start.
NODE=${1:?}; CONC=${2:?}; A=/perf_apps/yihou/dsv41_aklr_e2e_20261202
N=/perf_apps/yihou/dsv41_vllm_pd_20261119; S=$A/scripts; C=$N/runs/chain; D=/sgl-workspace/sglang/python/sglang/srt
LT=/data/yihou/dsv41_sgl/triton_cache; M=/data/yihou/dsv41_sgl/models/DeepSeek-V4.1-Flash
IMG=${IMG:-lmsysorg/sglang-rocm:v1.0.0-rocm724-mi35x-20261201}; O=$N/overlays/p8_vllm_on_main
OV="$N/overlays/e2_engram_gtt_main/engram.py:$D/layers/engram.py"; PRE=""
if [ "${AKLR:-0}" = 1 ]; then OV="$OV $A/wheel:/aklr_whl"; PRE="pip install --no-deps --no-index /aklr_whl/aklr-*.whl > /yihou/run/aklr_pip.log 2>&1; pip show aklr >> /yihou/run/aklr_pip.log 2>&1; "; fi
mkdir -p "$LT"
docker image inspect $IMG > /dev/null 2>&1 || docker pull $IMG > $C/pull-$NODE.log 2>&1 || { echo "$(date -u +%FT%TZ) go_oai2: image pull failed"; exit 1; }; CI=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111; docker image inspect $CI > /dev/null 2>&1 || docker pull $CI >> $C/pull-$NODE.log 2>&1
SRC=/perf_apps/data/models/DeepSeek-V4.1-Flash; mkdir -p $M
if [ "$(ls $M/*.safetensors 2>/dev/null | wc -l)" != 48 ]; then (cd $SRC && find . -type f -printf "%P\n" | xargs -P 24 -I{} sh -c "mkdir -p $M/\$(dirname {}) && cp --preserve=timestamps {} $M/{}"); fi
a=$(find $SRC -type f -printf "%s\n" | awk "{s+=\$1}END{print s}"); b=$(find $M -type f -printf "%s\n" | awk "{s+=\$1}END{print s}"); [ "$a" = "$b" ] || { echo "$(date -u +%FT%TZ) go_oai2: model size mismatch $a $b"; exit 1; }
[ "$(ls $M/*.safetensors 2>/dev/null | wc -l)" = 48 ] && [ -f $M/config.json ] || { echo "$(date -u +%FT%TZ) go_oai2: model not staged"; exit 1; }
[ -d $N/triton_cache_warm ] && cp -an $N/triton_cache_warm/. "$LT/" 2>/dev/null
PP=${PPOL:-cache_aware}; PP=${PP/cache_aware/ca}; PP=${PP/round_robin/rr}; [ "${DPOL:-round_robin}" = power_of_two ] && PP=${PP}p2; case "${RTENV:-}" in *least_requests*) PP=${PP}lr;; esac
T=s16-$NODE-2p1d4-$PP${MRD:+-mr$MRD}-m${MEM:-0.92}d${MEM_D:-0.90}; T=${T//_/}; T=${T//./}; R=$N/runs/$T; mkdir -p "$R"; echo "$(date -u +%FT%TZ) go_oai2: $T points ${POINTS:-$CONC}"
( for i in $(seq 1 720); do docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41-$T-d0" && break; sleep 5; done
  while docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41-$T-d0"; do t=$(date -u +%s)
    for p in 6100 6300 6200; do curl -s -m 5 http://127.0.0.1:$p/metrics 2>/dev/null | grep -E '^sglang:(num_[a-z_]+reqs|per_stage_req_latency_seconds|queue_time_seconds|kv_transfer_[a-z_]+|token_usage|cache_hit|gen_throughput|hicache|prompt_tokens_total|cached_tokens_total|prealloc|pending_prealloc)' | sed "s/^/$t $p /" >> "$R/stages.txt"; done
    sleep 15; done ) > /dev/null 2>&1 &
PD_PRE="$PRE" PD_CHECK=${CHECK:-} SGL_MODEL=$M PD_GEM_DIR=$N/ws/${GEMD:-gem_main} PD_SGL10=1 PD_IMG="$IMG" PD_ROUTER_KIND=sglrouter PD_RT_PPOL=${PPOL:-cache_aware} PD_RT_DPOL=${DPOL:-power_of_two} PD_VOLS="$OV" PD_HEALTH_TRIES=720 PD_P_SEF="" PD_GBS_D=${GBS_D:-256} PD_MR_D=${MRD:-$CONC} \
PD_TRITON_CACHE=$LT PD_GEM=1 PD_BOUNDED_REPLAY=1 PD_PIDHOST=1 \
PD_MODE=${MODE:-fast} PD_XFER=mooncake PD_IB=${IB:-ionic_2} PD_MC_DISABLE_HIP=1 PD_POINTS="${POINTS:-$CONC}" PD_MR_P=512 \
PD_P_ENV="${P_ENV_ADD:-}" \
PD_D_ENV="SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000 ${D_ENV_ADD:-}" \
PD_P_EXTRA="--mem-fraction-static ${MEM:-0.92} --swa-prefix-tails 2048 --chunked-prefill-size 32768 --enable-hierarchical-cache --hicache-ratio ${HIC:-1.5}" \
PD_D_EXTRA="--mem-fraction-static ${MEM_D:-0.90} --swa-prefix-tails 0" PD_RT_ENV="${RTENV:-}" bash $S/s3_pd_2p1d4_8a.sh "$T" "$CONC"
wait; echo "$(date -u +%FT%TZ) go_oai2: done"
