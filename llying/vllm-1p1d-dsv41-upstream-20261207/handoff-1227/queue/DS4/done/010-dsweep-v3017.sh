# DS4 010 (12-25): is node v3-017 slow? The example's decode steps were 14-21% slower there (cr-EX-010) and normal on v3-264
# (cr-EXA-010, same image). Same servers and cells as cr-DS3-020 / 030 on v3-039: 50x90k 28.6, 330x150k 72.2, 330xmix150k 74.5,
# 150xmix150k 47.2 ms. Phase 0 = the node's first round (not compared).
EST_MIN=60
entry_main() {
    DS_PHASES="0 1" DS_CELLS=50x90k,150xmix150k,330x150k,330xmix150k AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/dsweep.sh" $W/ab/ds/ex44d-nopr-reg.conf $W/ab/ds/n1225-reg.conf "$RUN"
}
# rc=0 node=crsuse2-m2m-v3-017 job=469230 run=cr-DS4-010-dsweep-v3017-1225T2137 start=2026-12-25T21:37:27Z min=29
