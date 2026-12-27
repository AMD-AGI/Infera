# E19 020 (12-15 16:3x): ABA arm B, DEBUG_HIP_DYNAMIC_QUEUES=0 on the prefill leg. Body = queue/E14/done/010-u16-c1152-pstatic.sh unchanged.
# u16 @ c1152 with DEBUG_HIP_DYNAMIC_QUEUES=0 on the prefill leg only (12-15 02:41). Same as
# queue/UA/done/030-u16-c1152-r2.sh (same image, overlays, arm, switches) + P_DIAG_ENV; 020 in the same queue runs that
# entry unchanged on the same node afterwards (same-node pair).
# Why: #72394's split overlaps its RCCL kernels with the expert kernels only when the two land on different HW queues /
# pipes. With HIP's default dynamic queues the comm stream can share the compute stream's queue (cr-E9: it moved there
# during decode512; cr-E11 pair 2: shared from the start in the recipe's prefill setting). With
# DEBUG_HIP_DYNAMIC_QUEUES=0 they were on separate queues and pipes in every snapshot, and #72394 gave +22% (alone,
# cr-E11 / cr-E12) and +7-10% (recipe's prefill setting, cr-E13) before and after decode512. The two default u16 rounds
# on v3-183 differed by 6% (794,702 / 842,331 tok/s/GPU), with the prefill full-step time 5-6% longer in every 15-min
# window of round 1. Decode keeps the default queues, to isolate the prefill leg.
IMAGE=infera-vllm-dsv41:3e836a927fe5-nc0e35334-m89994346-p2d4969d1
IMAGE_TAR_X=/shared_nfs/liyingli/images/infera-vllm-dsv41_3e836a927fe5-nc0e35334-m89994346-p2d4969d1.tar
SP=/usr/local/lib/python3.14/dist-packages
ARM=arms/u16-dmo.sh CONC=1152 GATE=1 UMBP_GB=800 SESSION_AFFINITY=off EST_MIN=200
EXTRA_INSTR="" AUX_PRIO=0 PROFILE_AT=0 STEPLOG=1 FP8_COMBINE=1 ROUTER_BACKLOG_SHIM=0
THP_OFF=0 UVA_VMM=0 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0
P_DIAG_ENV="DEBUG_HIP_DYNAMIC_QUEUES=0"
export IMAGE IMAGE_TAR_X SP ARM CONC GATE UMBP_GB SESSION_AFFINITY EST_MIN EXTRA_INSTR AUX_PRIO PROFILE_AT STEPLOG \
    FP8_COMBINE ROUTER_BACKLOG_SHIM THP_OFF UVA_VMM DP_NEVER_PAUSE HOSTALLOC_LOG P_DIAG_ENV
entry_main() {
    # The u16 image is not the nightly the ABAs used: check that its HIP runtime knows the variable before a 2-hour run.
    if ! docker image inspect "$IMAGE" > /dev/null 2>&1; then
        [[ -s $IMAGE_TAR_X ]] && timeout 1800 docker load -i "$IMAGE_TAR_X" > /dev/null 2>&1
    fi
    local n
    n=$(docker run --rm --entrypoint sh "$IMAGE" -c \
        'for f in $(find / -xdev -name "libamdhip64.so*" -type f 2>/dev/null); do echo "$f $(grep -a -c DEBUG_HIP_DYNAMIC_QUEUES "$f")"; done' 2>&1)
    echo "$(date -u +%FT%TZ) $RUN: HIP libraries in $IMAGE and their DEBUG_HIP_DYNAMIC_QUEUES line counts: ${n//$'\n'/; }" |
        tee -a "$W/logs/summary.log"
    if ! awk '$NF ~ /^[0-9]+$/ && $NF > 0 {ok = 1} END {exit !ok}' <<<"$n"; then
        echo "$(date -u +%FT%TZ) $RUN: pstatic check failed, pipeline not run: no HIP library in the image mentions DEBUG_HIP_DYNAMIC_QUEUES" |
            tee -a "$W/logs/summary.log"
        return 1
    fi
    bash "$snap/${QL_PIPELINE:-pipeline_cr.sh}"
}
# rc=0 node=crsuse2-m2m-v3-072 job=425771 run=cr-E19-020-u16-c1152-pstatic-1215T2120 start=2026-12-15T21:20:25Z min=126
