# DS 030 (12-25): where does the 44d stack get slower? 010: equal decode steps at uniform contexts up to 150k (x0.99-1.03),
# x1.10-1.14 with mixed lengths (15% of the requests above 262k). Same two stacks, contexts from 1k to 850k.
EST_MIN=100
entry_main() {
    DS_CELLS=50x90k,200x90k,330x150k,400x90k,330xmix150k,330xmix100k,50x200k,100x200k,50x300k,100x300k,50x600k,50x850k,330x1k AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/dsweep.sh" $W/ab/ds/t4.conf $W/ab/ds/ex44d.conf "$RUN"
}
# rc=0 node=crsuse2-m2m-v3-243 job=468025 run=cr-DS-030-dsweep-longctx-1225T1104 start=2026-12-25T11:04:49Z min=56
