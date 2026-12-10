#!/bin/bash
# go_rt.sh (2026-12-10, dsv41 router teammate) = packup_20261201/scripts/e1/go_oai_nk.sh (E1/E1b driver, openai) with:
#   - one derived image for BOTH router arms: 11-11 release image + amd-infera 0.3.4 + nats-py 2.16.0 (pip --no-deps, wheels
#     from this workspace's wheel/), so the engines are the same bits whichever router runs;
#   - lib7rt / s3_pd_2p1d4_7rt (PD_ROUTER=sgl|infera), containers yihou-dsv41rt-<tag>-*;
#   - router /metrics snapshots every 60 s into runs/<tag>/router_prom.txt (infera_router_* and sgl router lines).
# Engine config = E1b (r57 config, SIM acc 3.51, GEM, e1 Engram GTT overlay, HiCache ratio 1.5, P mem 0.85 / D 0.84, D MR 1024).
# Usage (on the node): go_rt.sh <node_tag(<=8)> <arm(<=10, [a-z0-9])> <conc>
#   arm env: ROUTER=sgl|infera (default sgl); sgl: PPOL/DPOL/RTENV/PD_RT_EXTRA as lib6; infera: INF_RT_ARGS (router flags after the
#   discovery/transport/tokenizer ones), INF_WORKER_EXTRA (extra infera.engine.sglang args), INF_KV_EVENTS (prefill, default on).
NODE=${1:?}; ARM=${2:?}; CONC=${3:?}
WS=/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_router_infera_20261210
N=/perf_apps/yihou/dsv41_vllm_pd_20261119; S=$WS/scripts; D=/sgl-workspace/sglang/python/sglang/srt
LT=/data/yihou/dsv41_sgl/triton_cache; M=/data/yihou/dsv41_sgl/models/DeepSeek-V4.1-Flash
BASE=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111
WHL_SHA=$(cat $WS/wheel/*.whl | sha256sum | cut -c1-12); IMG=yihou-dsv41rt-sglang:v0523-1111-infera034-$WHL_SHA
OV="$N/overlays/e1_engram_gtt/engram.py:$D/layers/engram.py"
LOG=$N/runs/chain/rt_$NODE.log; mkdir -p "$LT" $N/runs/chain
say() { echo "$(date -u +%FT%TZ) go_rt: $*" | tee -a "$LOG"; }
docker image inspect $BASE > /dev/null 2>&1 || docker pull $BASE > $N/runs/chain/pull-rt-$NODE.log 2>&1 || { say "base image pull failed"; exit 1; }
if ! docker image inspect $IMG > /dev/null 2>&1; then
  B=/data/yihou/dsv41rt_build; mkdir -p $B; cp $WS/wheel/*.whl $B/
  printf 'FROM %s\nCOPY *.whl /tmp/yihou_whl/\nRUN python3 -m pip install --no-deps --no-cache-dir /tmp/yihou_whl/*.whl && python3 -c "import infera.engine.sglang; from infera.server.launch_rust import _find_binary; print(_find_binary())"\n' $BASE > $B/Dockerfile
  docker build -t $IMG $B > $N/runs/chain/build-rt-$NODE.log 2>&1 || { say "derived image build failed"; exit 1; }
fi
say "image $IMG ($(docker image inspect -f '{{.Id}}' $IMG | cut -c8-19))"
SRC=/perf_apps/data/models/DeepSeek-V4.1-Flash; mkdir -p $M
if [ "$(ls $M/*.safetensors 2>/dev/null | wc -l)" != 48 ]; then say "staging model"; (cd $SRC && find . -type f -printf "%P\n" | xargs -P 24 -I{} sh -c "mkdir -p $M/\$(dirname {}) && cp --preserve=timestamps {} $M/{}"); fi
a=$(find $SRC -type f -printf "%s\n" | awk "{s+=\$1}END{print s}"); b=$(find $M -type f -printf "%s\n" | awk "{s+=\$1}END{print s}"); [ "$a" = "$b" ] || { say "model size mismatch $a $b"; exit 1; }
[ "$(ls $M/*.safetensors 2>/dev/null | wc -l)" = 48 ] && [ -f $M/config.json ] || { say "model not staged"; exit 1; }
[ -d $N/triton_cache_warm ] && cp -an $N/triton_cache_warm/. "$LT/" 2>/dev/null
T=rt10-$NODE-$ARM; R=$N/runs/$T; mkdir -p "$R"; say "$T router=${ROUTER:-sgl} conc $CONC"
( for i in $(seq 1 720); do docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41rt-$T-d0" && break; sleep 5; done
  k=0
  while docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41rt-$T-d0"; do t=$(date -u +%s)
    for p in 6100 6300 6200; do curl -s -m 5 http://127.0.0.1:$p/metrics 2>/dev/null | grep -E '^sglang:(num_[a-z_]+reqs|per_stage_req_latency_seconds|queue_time_seconds|kv_transfer_[a-z_]+|token_usage|cache_hit|gen_throughput|hicache|prompt_tokens_total|cached_tokens_total|prealloc|pending_prealloc)' | sed "s/^/$t $p /" >> "$R/stages.txt"; done
    k=$((k + 1)); if [ $((k % 4)) = 0 ]; then
      for rp in 8000 29000; do curl -s -m 5 http://127.0.0.1:$rp/metrics 2>/dev/null; done | grep -v '^#' | grep -E '^(infera_router_|sgl_router_|smg_)' | grep -v '_bucket' | sed "s/^/$t /" >> "$R/router_prom.txt"; fi
    sleep 15; done ) > /dev/null 2>&1 &
PD_IMG=$IMG PD_ROUTER=${ROUTER:-sgl} PD_INF_RT_ARGS="${INF_RT_ARGS:-}" PD_INF_WORKER_EXTRA="${INF_WORKER_EXTRA:-}" PD_INF_KV_EVENTS=${INF_KV_EVENTS:-on} \
PD_RT_NAME=$([ "${ROUTER:-sgl}" = infera ] && echo infera-router || echo sglang-router) PD_RT_VER=$([ "${ROUTER:-sgl}" = infera ] && echo 0.3.4 || echo 0.3.2) \
SGL_MODEL=$M PD_GEM_DIR=$N/ws/gem PD_RT_PPOL=${PPOL:-cache_aware} PD_RT_DPOL=${DPOL:-power_of_two} PD_VOLS="$OV" PD_HEALTH_TRIES=720 PD_P_SEF="" PD_GBS_D=${GBS_D:-256} PD_MR_D=${MRD:-1024} \
PD_TRITON_CACHE=$LT PD_GEM=1 PD_BOUNDED_REPLAY=1 PD_PIDHOST=1 \
PD_MODE=${MODE:-fast} PD_XFER=mooncake PD_IB=${IB:-ionic_2} PD_MC_DISABLE_HIP=1 PD_POINTS="${POINTS:-$CONC}" PD_MR_P=512 \
PD_P_ENV="${P_ENV_ADD:-HSA_NO_SCRATCH_RECLAIM=1 HSA_ENABLE_QUEUE_FAULT_MESSAGE=1 SGLANG_ENGRAM_HOST_GTT=1 HSA_USERPTR_FOR_PAGED_MEM=0 SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank}" \
PD_D_ENV="SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000 ${D_ENV_ADD:-HSA_NO_SCRATCH_RECLAIM=1 HSA_ENABLE_QUEUE_FAULT_MESSAGE=1 SGLANG_ENGRAM_HOST_GTT=1 HSA_USERPTR_FOR_PAGED_MEM=0 SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank}" \
PD_P_EXTRA="--mem-fraction-static ${MEM:-0.85} --swa-prefix-tails 2048 --chunked-prefill-size 32768 --enable-hierarchical-cache --hicache-ratio ${HIC:-1.5}" \
PD_D_EXTRA="--mem-fraction-static ${MEM_D:-0.84} --swa-prefix-tails 0" PD_RT_ENV="${RTENV-SGLANG_ROUTER_P2C_LOAD_METRIC=least_requests}" PD_RT_EXTRA="${PD_RT_EXTRA:-}" \
  bash $S/s3_pd_2p1d4_7rt.sh "$T" "$CONC"
wait; say "done $T"
