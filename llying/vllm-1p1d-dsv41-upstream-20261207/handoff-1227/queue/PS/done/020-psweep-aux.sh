# PS 020 (12-25): the final example without (A) and with (B) the high-priority aux stream.
EST_MIN=40
entry_main() {
    DS_PHASES="1 2" AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/psweep.sh" $W/ab/ps/p-n25.conf $W/ab/ps/p-n25aux.conf "$RUN"
}
# rc=0 node=crsuse2-m2m-v3-133 job=469572 run=cr-PS-020-psweep-aux-1226T0026 start=2026-12-26T00:26:58Z min=33
