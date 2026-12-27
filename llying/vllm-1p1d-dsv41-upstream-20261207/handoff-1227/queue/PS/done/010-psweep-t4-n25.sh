# PS 010 (12-25): prefill steps, T4R's stack (A) against the final example (B). Phase 0 = first round, not compared.
EST_MIN=60
entry_main() {
    DS_PHASES="0 1 2" AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/psweep.sh" $W/ab/ps/p-t4.conf $W/ab/ps/p-n25.conf "$RUN"
}
# rc=0 node=crsuse2-m2m-v3-133 job=469572 run=cr-PS-010-psweep-t4-n25-1225T2250 start=2026-12-25T22:50:54Z min=58
