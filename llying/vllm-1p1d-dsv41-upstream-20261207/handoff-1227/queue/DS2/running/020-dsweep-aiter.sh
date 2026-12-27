# DS2 020 (12-25): aiter alone: amd_kernels off in both, stock aiter 0.1.31.post1 (A) against 0.1.30.post2 (B).
EST_MIN=60
entry_main() {
    :
    DS_PHASES="1 2" DS_CELLS=50x90k,330x150k,330xmix150k,330xmix100k,50xmix150k,150xmix150k,330x90k,330x90k+1x850k,240x90k+1x850k AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/dsweep.sh" $W/ab/ds/ex44d-nopr-noak.conf $W/ab/ds/ex44d-nopr-noak-aiter030.conf "$RUN"
}
