#!/usr/bin/env bash
# Queue guard: GATE_ITEM's smoke and gsm8k must have passed (rc=0) before the queue entries matching HOLD_GLOB run;
# otherwise they are parked (.held) and the rest of the queue goes on.
#   guard_gate.sh GATE_ITEM HOLD_GLOB [DECODE_LOG_PATTERN]   e.g. guard_gate.sh B0bestixpggdf-fp4idx-tkb-gate '182-*'
# With DECODE_LOG_PATTERN, the gate's decode log must also contain it (proof that a switch took effect).
W=/home/liyingli/bench_agentx/sglang-main-20261203
S=$W/results/summary.txt
gate=${1:?gate item}; glob=${2:?queue glob}; need=${3:-}
need_ok=1
if [[ -n $need ]]; then zcat "$W/results/$gate/glm52_agentx-decode.docker.log.gz" 2>/dev/null | grep -q -- "$need" || need_ok=0; fi
if ((need_ok)) && grep -q "\[$gate\] smoke rc=0" "$S" && grep -q "\[$gate\] gsm8k rc=0" "$S"; then
    echo "$(date -u +%FT%TZ) [guard] $gate passed, $glob proceeds" | tee -a "$S"; exit 0
fi
for f in "$W"/queue/$glob; do [[ $f == *.sh && -e $f ]] && mv "$f" "${f%.sh}.held"; done
echo "$(date -u +%FT%TZ) [guard] $gate not passed (need_ok=$need_ok): $glob held" | tee -a "$S"
