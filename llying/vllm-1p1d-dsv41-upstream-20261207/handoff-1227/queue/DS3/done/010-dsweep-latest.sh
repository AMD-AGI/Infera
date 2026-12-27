# DS3 010 (12-25): does the 12-25 nightly still have the slowdown? 44d without PRs (A) against it (B), extensible KV cache off.
EST_MIN=100
entry_main() {
    :
    DS_PHASES="0 1 2" DS_CELLS=50x90k,330x150k,330xmix150k,330xmix100k,50xmix150k,150xmix150k,330x90k,330x90k+1x850k,240x90k+1x850k AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/dsweep.sh" $W/ab/ds/ex44d-nopr-reg.conf $W/ab/ds/n1225-reg.conf "$RUN"
}
# rc=0 node=crsuse2-m2m-v3-039 job=468910 run=cr-DS3-010-dsweep-latest-1225T1643 start=2026-12-25T16:43:14Z min=57
