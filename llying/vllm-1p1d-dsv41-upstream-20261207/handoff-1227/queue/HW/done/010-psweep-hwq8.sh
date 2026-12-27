# HW 010 (12-26): slow prefill starts: HIP's default 4 hardware queues (A) against GPU_MAX_HW_QUEUES=8 (B), 3 starts each after the
# node's first round (phase 0, not compared). The static mapping (PS 035 / HQ 010) is slow at every start.
EST_MIN=80
entry_main() {
    DS_PHASES="0 1 2 3" AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/psweep.sh" $W/ab/ps/p-n25.conf $W/ab/ps/p-n25-hwq8.conf "$RUN"
}
# rc=0 node=crsuse2-m2m-v3-026 job=470125 run=cr-HW-010-psweep-hwq8-1226T0316 start=2026-12-26T03:16:44Z min=63
