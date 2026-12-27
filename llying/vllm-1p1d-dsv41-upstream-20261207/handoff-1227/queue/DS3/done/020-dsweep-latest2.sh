# DS3 020 (12-25): the rounds DS3 010 lost (its phase 1 had no 44d server: my start-up trial still held the GPUs). 44d without
# PRs (A) against the 12-25 nightly (B), extensible KV cache off, B with the MoE table without `_unsorted` rows.
EST_MIN=60
entry_main() {
    DS_PHASES="1 2" DS_CELLS=50x90k,330x150k,330xmix150k,330xmix100k,50xmix150k,150xmix150k,330x90k,330x90k+1x850k,240x90k+1x850k AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/dsweep.sh" $W/ab/ds/ex44d-nopr-reg.conf $W/ab/ds/n1225-reg.conf "$RUN"
}
# rc=0 node=crsuse2-m2m-v3-039 job=468910 run=cr-DS3-020-dsweep-latest2-1225T1740 start=2026-12-25T17:40:18Z min=34
