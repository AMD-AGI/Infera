# HQ 010 (12-26): how often does a prefill start land in the slow state (16k steps ~490 ms instead of ~400; 1 of 6 starts of the
# final image so far)? Default HIP queues (A) against DEBUG_HIP_DYNAMIC_QUEUES=0 (B), 4 starts each on this node after the node's first round (phase 0, not compared).
EST_MIN=100
entry_main() {
    DS_PHASES="0 1 2 3 4" AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/psweep.sh" $W/ab/ps/p-n25.conf $W/ab/ps/p-n25-static.conf "$RUN"
}
# rc=0 node=crsuse2-m2m-v3-026 job=469869 run=cr-HQ-010-psweep-static-1226T0118 start=2026-12-26T01:18:35Z min=81
