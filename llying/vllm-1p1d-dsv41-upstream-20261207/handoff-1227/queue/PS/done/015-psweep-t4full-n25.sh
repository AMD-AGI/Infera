# PS 015 (12-25): T4R's prefill as deployed, fused Q RoPE included (A), against the final example (B).
EST_MIN=40
entry_main() {
    DS_PHASES="1 2" AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/psweep.sh" $W/ab/ps/p-t4full.conf $W/ab/ps/p-n25.conf "$RUN"
}
# rc=0 node=crsuse2-m2m-v3-133 job=469572 run=cr-PS-015-psweep-t4full-n25-1225T2349 start=2026-12-25T23:49:05Z min=37
