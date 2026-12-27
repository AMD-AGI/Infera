# DS 035 (12-25): 026 showed the base alone (no PRs) is x1.10 in the mixed cells. Which component? 44d without PRs, with the
# T4R image's aiter + flydsl (A) or its amd-kernels (B). Same node as 026: 330xmix150k was 77.6 ms on 12-07, 85 ms on 44d;
# 330xmix100k 75.9 / 83.3. The configuration that returns to the 12-07 value names the component; neither = vLLM itself.
# New cells: mixes at low request counts (the AgentX decode was slower there too) and one 850k request among 90k ones.
EST_MIN=70
entry_main() {
    DS_PHASES="1 2" DS_CELLS=50x90k,330x150k,330xmix150k,330xmix100k,50xmix150k,150xmix150k,330x90k+1x850k,330x90k,240x90k+1x850k AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/dsweep.sh" $W/ab/ds/ex44d-nopr-aiter030.conf $W/ab/ds/ex44d-nopr-ak1203.conf "$RUN"
}
# rc=1 node=crsuse2-m2m-v3-243 job=468025 run=cr-DS-035-dsweep-swap-1225T1201 start=2026-12-25T12:01:07Z min=2
