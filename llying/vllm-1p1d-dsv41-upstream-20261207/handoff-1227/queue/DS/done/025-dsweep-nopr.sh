# DS 025 (12-25, user): the two images of 010 without any PR: vLLM 899943466 (12-07) against 44d15cc43 (12-14). B slower in the
# mixed cell = the base causes it; equal = the PRs on the newer base do. Replaces 020 (12-06 vs latest nightly: two variables).
EST_MIN=100
entry_main() {
    DS_CELLS=50x90k,200x90k,330x150k,400x90k,330xmix150k,330xmix100k,50x200k,100x200k,50x300k,100x300k,50x600k,50x850k,330x1k AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/dsweep.sh" $W/ab/ds/t4-nopr.conf $W/ab/ds/ex44d-nopr.conf "$RUN"
}
# rc=1 node=crsuse2-m2m-v3-243 job=468025 run=cr-DS-025-dsweep-nopr-1225T1005 start=2026-12-25T10:05:09Z min=2
