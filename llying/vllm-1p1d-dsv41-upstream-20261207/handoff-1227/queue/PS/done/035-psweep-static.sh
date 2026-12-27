# PS 035 (12-26): how often does a prefill start land in the slow state (16k steps ~490 ms instead of ~400; 1 of 6 starts of the
# final image so far)? Default HIP queues (A) against DEBUG_HIP_DYNAMIC_QUEUES=0 (B), 4 starts each on this node.
EST_MIN=80
entry_main() {
    DS_PHASES="1 2 3 4" AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/psweep.sh" $W/ab/ps/p-n25.conf $W/ab/ps/p-n25-static.conf "$RUN"
}
# rc=0 node=crsuse2-m2m-v3-133 job=469572 run=cr-PS-035-psweep-static-1226T0132 start=2026-12-26T01:32:00Z min=63
