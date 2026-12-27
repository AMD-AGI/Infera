# DS 040 (12-25): does the latest stock nightly still have it? 44d15cc43 without PRs (A) against the 12-25 nightly (B).
EST_MIN=100
entry_main() {
    DS_CELLS=50x90k,200x90k,330x150k,400x90k,330xmix150k,330xmix100k,50x200k,100x200k,50x300k,100x300k,50x600k,50x850k,330x1k AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/dsweep.sh" $W/ab/ds/ex44d-nopr.conf $W/ab/ds/n1225.conf "$RUN"
}
# rc=1 node=crsuse2-m2m-v3-243 job=468025 run=cr-DS-040-dsweep-latest-1225T1203 start=2026-12-25T12:03:20Z min=38
