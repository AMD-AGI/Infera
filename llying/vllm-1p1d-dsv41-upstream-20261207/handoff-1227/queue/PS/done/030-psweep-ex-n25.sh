# PS 030 (12-25): the 12-18 example (A) against the final one (B): what the 12-25 base costs on prefill.
EST_MIN=40
entry_main() {
    DS_PHASES="1 2" AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/psweep.sh" $W/ab/ps/p-ex.conf $W/ab/ps/p-n25.conf "$RUN"
}
# rc=0 node=crsuse2-m2m-v3-133 job=469572 run=cr-PS-030-psweep-ex-n25-1226T0100 start=2026-12-26T01:00:42Z min=31
