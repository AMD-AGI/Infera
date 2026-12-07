# K/012 (12-07): k60 bring-up retry with more decode KV: D GMU 0.92 + MoRI heap 8G (the first k60 smoke needed GMU 0.89; KV 92 GiB
# vs k45 108 GiB). On success write queue/K/k60_mem.env so K/020 and K/040 use these settings; on failure they keep 0.89 / 16G.
EST_MIN=40
entry_main() {
    export ARM=arms/k60-dep2-8a13616.sh CONC=1152 GATE=0 STOP_AFTER_SMOKE=1 K60_D_GMU=0.92 K60_MORI_HEAP=8G AX_RETRY_S=0
    source "$W/queue/_c30.inc"; export ARM=arms/k60-dep2-8a13616.sh CONC=1152 GATE=0 STOP_AFTER_SMOKE=1
    bash "$W/logs/snap/$RUN/pipeline_cr.sh"; local rc=$?
    if (( rc == 0 )) && grep -q "$RUN: smoke rc=0" "$W/logs/summary.log" && ! grep -q "$RUN: retrying" "$W/logs/summary.log"; then
        printf 'K60_D_GMU=0.92\nK60_MORI_HEAP=8G\n' > "$W/queue/K/k60_mem.env"
        echo "$(ts) $RUN: k60 GMU 0.92 + MoRI 8G OK -> queue/K/k60_mem.env" >> "$W/logs/summary.log"
    fi
    return 0
}
# rc=0 node=crsuse2-m2m-v3-244 job=391340 run=cr-K-012-k60-smoke-mem-1207T1141 start=2026-12-07T11:41:03Z min=15
