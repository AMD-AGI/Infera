# DS 020 (12-25): the same decode sweep on two stock ROCm nightlies without PRs: 12-06 (A, u16's base) against 12-25 (B).
# Slower B = the regression is in vLLM / aiter / amd-kernels; equal = it comes from our PRs on the newer base. Follows 010
# on the same node. Cells changed 12-25 09:5x: 010 showed B slower only in the mixed-length cell (x1.10-1.14), so long contexts are added.
EST_MIN=130
entry_main() {
    DS_CELLS=50x90k,200x90k,330x150k,400x90k,330xmix150k,330xmix100k,50x200k,100x200k,50x300k,100x300k,50x600k,50x850k,330x1k AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/dsweep.sh" $W/ab/ds/n1206.conf $W/ab/ds/n1225.conf "$RUN"
}
# rc=1 node=crsuse2-m2m-v3-243 job=468025 run=cr-DS-020-dsweep-nightlies-1225T0956 start=2026-12-25T09:56:39Z min=8
