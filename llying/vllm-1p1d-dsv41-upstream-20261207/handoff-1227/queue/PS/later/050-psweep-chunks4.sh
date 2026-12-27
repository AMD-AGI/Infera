# PS 050 (12-26): the prefill MoE split in 3 slices (A, the recipe) against 4 (B), on the 12-25 base.
EST_MIN=40
entry_main() {
    DS_PHASES="1 2" AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/psweep.sh" $W/ab/ps/p-n25.conf $W/ab/ps/p-n25-c4.conf "$RUN"
}
