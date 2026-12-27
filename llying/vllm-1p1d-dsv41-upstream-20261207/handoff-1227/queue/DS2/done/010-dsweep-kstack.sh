# DS2 010 (12-25): 44d without PRs, stock (A) against the 12-07 image's kernel stack (B: aiter, flydsl, amd-kernels). B back at the
# 12-07 step time in the mixed cells = a kernel package causes the slowdown; B still slow = vLLM itself.
EST_MIN=90
entry_main() {
    bash "$W/scripts/ds_extract3.sh"
    DS_PHASES="0 1 2" DS_CELLS=50x90k,330x150k,330xmix150k,330xmix100k,50xmix150k,150xmix150k,330x90k,330x90k+1x850k,240x90k+1x850k AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/dsweep.sh" $W/ab/ds/ex44d-nopr.conf $W/ab/ds/ex44d-nopr-kstack.conf "$RUN"
}
# rc=0 node=crsuse2-m2m-v3-264 job=468921 run=cr-DS2-010-dsweep-kstack-1225T1644 start=2026-12-25T16:44:38Z min=53
