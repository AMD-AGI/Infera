# DS3 030 (was DS2 015) (12-25): DS2 010 again with realistic index keys (instr/lyl_decode_bench.py of 17:4x: random MXFP4 codes; before, all
# zeros = every score tied, the top-k's slowest path). Does the kernel stack still matter? No warm-up: same node as 010.
EST_MIN=60
entry_main() {
    bash "$W/scripts/ds_extract3.sh"
    DS_PHASES="1 2" DS_CELLS=50x90k,150xmix150k,250xmix150k,330x90k,330x150k,330xmix150k,330xmix100k,330x90k+1x850k AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/dsweep.sh" $W/ab/ds/ex44d-nopr.conf $W/ab/ds/ex44d-nopr-kstack.conf "$RUN"
}
# rc=0 node=crsuse2-m2m-v3-039 job=468910 run=cr-DS3-030-dsweep-kstack-rnd-1225T1814 start=2026-12-25T18:14:32Z min=33
