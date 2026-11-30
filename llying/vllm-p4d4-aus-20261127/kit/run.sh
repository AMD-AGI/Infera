#!/usr/bin/env bash
# One P4D4 point, end to end: [eval] fresh deployment with real MTP acceptance -> InferenceX eval at the benchmark
# concurrency; [score] fresh deployment with the golden synthetic acceptance -> NIC / engine counters -> InferenceX AgentX.
#   run.sh VARIANT OUT_DIR
# VARIANT: kit/variants/<name>.env (image + per-variant engine args). Env: CONC (152), STEPS ("eval score"), FAST (0).
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
variant=${1:?variant} out=${2:?out dir}
set -a   # the variant's and env.sh's settings reach engine/up.sh, agentx.sh and eval.sh
. "$K/variants/$variant.env"
. "$K/env.sh"
set +a
CONC=${CONC:-152}
mkdir -p "$out"
IP=$(ip -o -4 route get 8.8.8.8 | awk '{for (i = 1; i < NF; i++) if ($i == "src") print $(i + 1)}')
murls="http://$IP:27201 http://$IP:27301"
[[ "${MODE:-pd}" == mix ]] && murls="http://$IP:27201"
rc=0
STEPS=${STEPS:-eval score}   # space or comma separated
for step in ${STEPS//,/ }; do
    d=$out/$step
    mkdir -p "$d"
    bash "$K/down.sh"
    # The previous deployment's VRAM can take a while to come back after its containers go: wait until every GPU is
    # nearly empty (sysfs, no container needed), at most 10 minutes.
    for i in $(seq 60); do
        busy=$(for f in /sys/class/drm/card*/device/mem_info_vram_used; do echo $(( $(cat "$f") >> 30 )); done | awk '$1 > 4' | wc -l)
        (( busy == 0 )) && break; sleep 10
    done
    if [[ "$step" == eval ]]; then
        SIM_AL="" bash "$K/engine/up.sh" "$d" > "$d/up.log" 2>&1 || { echo "$(ts) $variant eval: deployment failed ($(tail -1 "$d/up.log"))"; rc=1; continue; }
        IMAGE=$IMAGE MTP_N=$MTP_N bash "$K/eval.sh" "$d/eval" "$(cat "$d/router_url")" "$CONC" "$murls" > "$d/eval.log" 2>&1 || rc=1
        echo "$(ts) $variant eval C$CONC: $(cat "$d/eval/eval-rc.txt" 2>/dev/null) $(grep -a -E 'GSM8K rc|AL gate rc' "$d/eval.log" | tr '\n' ' ')"
    else
        SIM_AL=$(golden_al "$MTP_N") bash "$K/engine/up.sh" "$d" > "$d/up.log" 2>&1 || { echo "$(ts) $variant score: deployment failed ($(tail -1 "$d/up.log"))"; rc=1; continue; }
        for n in /sys/class/infiniband/*; do echo "$(basename "$n") $(cat "$n/ports/1/counters/port_xmit_data" "$n/ports/1/counters/port_rcv_data" 2>/dev/null | paste -sd' ')"; done > "$d/nic0.txt"
        for m in $murls; do curl -s -m 30 "$m/metrics"; done > "$d/metrics0.txt"
        # Engine gauges every 10 s (per DP rank) for the decode balance analysis; stopped after the client.
        rm -f "$d/samples.stop"
        ( python3 "$K/tools/metrics_sampler.py" "$d/samples.jsonl" 10 9000 $murls ) > "$d/sampler.log" 2>&1 &
        smp=$!
        FAST=${FAST:-0} IMAGE=$IMAGE MTP_N=$MTP_N bash "$K/agentx.sh" "$d/agentx" "$(cat "$d/router_url")" "$CONC" "$murls" > "$d/agentx.log" 2>&1 || rc=1
        for n in /sys/class/infiniband/*; do echo "$(basename "$n") $(cat "$n/ports/1/counters/port_xmit_data" "$n/ports/1/counters/port_rcv_data" 2>/dev/null | paste -sd' ')"; done > "$d/nic1.txt"
        for m in $murls; do curl -s -m 30 "$m/metrics"; done > "$d/metrics1.txt"
        kill "$smp" 2> /dev/null; wait "$smp" 2> /dev/null
        [[ "${MODE:-pd}" == mix ]] || python3 "$K/tools/dp_balance.py" "$d/samples.jsonl" 27301 $( [[ "${FAST:-0}" == 1 ]] && echo 600 || echo 1500 ) > "$d/dp_balance.txt" 2>&1
        echo "$(ts) $variant score C$CONC $( [[ "${FAST:-0}" == 1 ]] && echo FAST): $(tail -2 "$d/agentx/score.txt" 2>/dev/null | tr '\n' ' ')"
    fi
    for c in vpd-prefill vpd-decode vpd-mix vpd-router; do docker inspect "$c" > /dev/null 2>&1 && docker logs "$c" 2>&1 | gzip > "$d/logs/$c.full.log.gz"; done
done
bash "$K/down.sh"
exit $rc
