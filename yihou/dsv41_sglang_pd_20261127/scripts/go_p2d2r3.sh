#!/bin/bash
# go_p2d2r3.sh = go_p2d2r2.sh (be10dfea) + per-slot launcher env DENV_A / DENV_B (e.g. "PD_D_NO_DPLMHEAD=1 PD_GBS_D=256"), entry s3_pd_p2d2d.sh.
# go_p2d2r2.sh = go_p2d2r.sh (553cfc2d) + per-slot decode extra args DX_A / DX_B.
# go_p2d2r.sh = go_p2d2.sh (170b70c1) + lib3: per-slot router extra (RX_A/RX_B), prefill shared-experts-fusion flag (SEF_A/SEF_B),
# P chunk CHUNK_P (default 32768 = 16,384 per DP rank as vLLM), PROF fires 120 s after the PROFILING phase starts.
# P2D2 same-time A/B on one 8-GPU node (2026-11-30): slot 0 (GPUs 0-3, router 8000, NIC ionic_2) runs A, slot 1 (GPUs 4-7, router
# 8100, NIC ${IB_B:-ionic_6}) runs B, both at the same per-4-GPU concurrency (default c640 = vLLM 1P1D c640 per 4 GPUs). Both halves
# always get HiCache 1.5 (user rule). Run names: s14-<node>-<tag>-p2d2 (point tag ...-c<conc>). Warm Triton cache seeded.
# Usage: go_p2d2.sh <job> <node_tag> <conc> <A_tag> "<A P extra>" "<A P env>" "<A PD_VOLS>" <B_tag> "<B P extra>" "<B P env>" "<B PD_VOLS>"
# Optional env: PROF=1 (8-step P trace per slot 240 s after warmup), ACC=1 (GSM8K-200 per slot after warmup), IB_A / IB_B.
JOB=${1:?}; NODE=${2:?}; CONC=${3:?}; N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; S=$N/ws/scripts/sgl; C=$N/runs/chain
LT=/mnt/m2m_nobackup/yihou/dsv41_sgl/triton_cache
M=/mnt/m2m_nobackup/yihou/dsv41_llying_repro/models/DeepSeek-V4.1-Flash; IMG=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111
mkdir -p /mnt/m2m_nobackup/yihou/dsv41_sgl "$LT"
bash $N/llying_repro/w/scripts/stage_model.sh > $C/stage-$NODE.log 2>&1 &
docker image inspect $IMG > /dev/null 2>&1 || docker pull $IMG > $C/pull-$NODE.log 2>&1
wait
[ -f "$M/.complete" ] || { echo "$(date -u +%FT%TZ) go_p2d2: model not staged"; exit 1; }
[ -d $N/triton_cache_warm ] && cp -an $N/triton_cache_warm/. "$LT/" && echo "$(date -u +%FT%TZ) go_p2d2: seeded $(find "$LT" -type f | wc -l) triton files"
side() {  # <slot> <tag> <P extra> <P env> <PD_VOLS> <ib> <pid offset base> <router extra> <P shared-experts-fusion flag or "">
  local RX=$8 SEF=$9 DX=${10} DENV=${11} SL=$1 T=s14-$NODE-$2-p2d2 PX="--chunked-prefill-size ${CHUNK_P:-32768} $3 --enable-hierarchical-cache --hicache-ratio 1.5" PE=$4 V=$5 IB=$6 OFF=$7
  local R=$N/runs/$T PM=$((6100 + 200 * SL)) DM=$((6200 + 200 * SL)) RT=$((8000 + 100 * SL)); mkdir -p "$R"
  echo "$(date -u +%FT%TZ) go_p2d2: slot $SL $T PX=$PX PE=$PE ib=$IB"
  ( for i in $(seq 1 480); do docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41-$T-d0" && break; sleep 5; done
    while docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41-$T-d0"; do
      t=$(date -u +%s)
      for p in $PM $DM; do
        curl -s -m 3 http://127.0.0.1:$p/metrics 2>/dev/null | grep -E '^sglang:(num_|gen_throughput|token_usage|cache_hit|kv_transfer|queue_time|spec|hicache|prompt_tokens_total|cached_tokens_total|prefill_effective|evict)' | sed "s/^/$t $p /" >> "$R/gauges.txt"
      done; sleep 5; done ) > /dev/null 2>&1 &
  if [ "${PROF:-0}" = 1 ]; then ( for i in $(seq 1 480); do grep -q "Phase profiling" $N/runs/$T-c$CONC/bench/client.log 2>/dev/null && break; sleep 15; done
    sleep 120; curl -s -m 60 -X POST http://127.0.0.1:$PM/start_profile -H 'Content-Type: application/json' -d "{\"output_dir\": \"/tmp/prof_$T\", \"num_steps\": 8, \"profile_by_stage\": true, \"activities\": [\"CPU\",\"GPU\"], \"with_stack\": false, \"record_shapes\": false, \"detailed_annotations\": true, \"profile_prefix\": \"$T\"}"
    sleep 120; mkdir -p $R/prof_p0; cp /mnt/m2m_nobackup/yihou/dsv41_sgl/$T/p0/tmp/prof_$T/*.trace.json.gz $R/prof_p0/ 2>/dev/null ) > $C/prof_$T.log 2>&1 & fi
  if [ "${ACC:-0}" = 1 ]; then ( for i in $(seq 1 720); do grep -q "Phase warmup" $N/runs/$T-c$CONC/bench/client.log 2>/dev/null && break; sleep 15; done
    docker run --rm --network host -v $N/acc:/acc -v $N/llying_repro/w/data/gsm8k_test.jsonl:/data/gsm8k_test.jsonl:ro -v $R:/out $IMG \
      python3 /acc/gsm8k_acc.py --data /data/gsm8k_test.jsonl --url http://127.0.0.1:$RT --n 200 --par 16 --out /out/acc_gsm8k_v2.json ) > $R/acc_gsm8k_v2.log 2>&1 & fi
  PD_P_SEF="$SEF" PD_RT_EXTRA="$RX" PD_SLOT=$SL PD_VOLS="$V" PD_TRITON_CACHE=$LT PD_GEM=1 PD_BOUNDED_REPLAY=1 PD_PIDHOST=0 PD_PID_OFFSET_p0=$OFF PD_PID_OFFSET_d0=$((OFF + 30000)) \
  PD_STAGGER=0 PD_MODE=fast PD_XFER=mooncake PD_IB=$IB PD_MC_DISABLE_HIP=1 SPUR_JOB_ID=$JOB PD_POINTS=$CONC PD_MR_P=512 PD_P_ENV="$PE" \
  PD_D_ENV="SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000" PD_P_EXTRA="--mem-fraction-static 0.85 --swa-prefix-tails 2048 $PX" \
  PD_D_EXTRA="--mem-fraction-static 0.85 --swa-prefix-tails 0 $DX" env ${DENV:-PD_NOOP=1} bash $S/s3_pd_p2d2d.sh "$T" "$CONC"
  wait
}
side 0 "${4:?}" "$5" "$6" "$7" "${IB_A:-ionic_2}" 0 "${RX_A:-}" "${SEF_A:-}" "${DX_A:-}" "${DENV_A:-}" > $C/p2d2_$NODE-A.log 2>&1 &
sleep 60   # stagger the two bring-ups (NCCL init / model load)
side 1 "${8:?}" "$9" "${10}" "${11}" "${IB_B:-ionic_6}" 60000 "${RX_B:-}" "${SEF_B:-}" "${DX_B:-}" "${DENV_B:-}" > $C/p2d2_$NODE-B.log 2>&1 &
wait
echo "$(date -u +%FT%TZ) go_p2d2: done"
