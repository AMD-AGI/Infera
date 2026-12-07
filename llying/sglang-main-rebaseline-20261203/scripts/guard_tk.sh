#!/usr/bin/env bash
# Queue guard before the tk scoring items: they run only if the burst checks passed (bench rc=0, gate smoke rc=0 and
# gsm8k rc=0). Otherwise park them (.held) and queue a W=125k C136 repeat instead, so the node keeps doing useful work.
W=/home/liyingli/bench_agentx/sglang-main-20261203
S=$W/results/summary.txt
ok=1
grep -q "\[fp4topk-bench\] end rc=0" "$S" || ok=0
grep -q "\[B0bestixpggdf-fp4idx-tk-gate\] smoke rc=0" "$S" || ok=0
grep -q "\[B0bestixpggdf-fp4idx-tk-gate\] gsm8k rc=0" "$S" || ok=0
if ((ok)); then
    echo "$(date -u +%FT%TZ) [guard-tk] burst checks passed, tk scoring proceeds" | tee -a "$S"
    exit 0
fi
for f in "$W"/queue/177c5-*.sh "$W"/queue/177c6-*.sh "$W"/queue/177c7-*.sh; do [[ -e $f ]] && mv "$f" "${f%.sh}.held"; done
echo "OVR=\"DECODE_REQUEST_WEIGHT=125000\" bash $W/scripts/run_item.sh B0bestixpggdf-fp4idx-w125k-c136-rep B0bestixpggdf-fp4idx score 136" > "$W/queue/177c8-B0bestixpggdf-fp4idx-w125k-c136-rep.sh"
echo "$(date -u +%FT%TZ) [guard-tk] burst checks not passed yet: tk items held, W=125k C136 repeat queued" | tee -a "$S"
