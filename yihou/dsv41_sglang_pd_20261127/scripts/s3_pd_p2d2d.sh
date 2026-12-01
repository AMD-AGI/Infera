#!/bin/bash
# SGLang PD P2D2 on 4 GPUs (2026-11-30, user decision: like vLLM 1P1D on 4 GPUs, per-GPU concurrency matched; c640/4 GPUs =
# vLLM c640 on 4 GPUs). P = TP2 DPA2 EP2, D = TP2 DPA2 EP2; same engine args as s3_pd_a_p4d4_acc.sh otherwise. Score denominator 4.
# PD_SLOT=0: P GPUs 0,1 / D 2,3, ports P 6100 D 6200 router 8000; PD_SLOT=1: P 4,5 / D 6,7, ports P 6300 D 6400 router 8100.
# Two slots can run side by side on one node (lib2: router/prometheus ports are parameters; disjoint NCCL/bootstrap/engine-info ports).
# s3_pd_p2d2d.sh = s3_pd_p2d2r.sh (2b586630) + PD_D_NO_DPLMHEAD=1 drops --enable-dp-lm-head on the decode engine only.
# s3_pd_p2d2r.sh = s3_pd_p2d2.sh (89c2d737) sourcing lib3 (router extra args via PD_RT_EXTRA).
# Usage (on the node): PD_SLOT=<0|1> s3_pd_p2d2.sh <tag> <conc>
source "$(dirname "$0")/s3_pd_lib3.sh"
case "${PD_SLOT:-0}" in
  0) PG=0,1 DG=2,3 PP=6100 PN=17500 PB=28998 PE=26789 DP=6200 DN=17600 DB=28999 DE=26790 RT=8000 RP=29000 ;;
  1) PG=4,5 DG=6,7 PP=6300 PN=17700 PB=28996 PE=26791 DP=6400 DN=17800 DB=28997 DE=26792 RT=8100 RP=29100 ;;
  *) echo "bad PD_SLOT" >&2; exit 2 ;;
esac
export PD_RT_PORT=$RT PD_RT_PROM=$RP PD_PORTS="$PP $PN $PB $PE $DP $DN $DB $DE" PD_GPUS=4
pd_init "$1"; CONC=${2:?conc}
say "P2D2 slot=${PD_SLOT:-0} P gpus=$PG D gpus=$DG router=$RT ib=$PD_IB"
PD_MR_P=${PD_MR_P:-256}; PD_MR_D=${PD_MR_D:-$CONC}; PD_GBS_D=${PD_GBS_D:-$(( (CONC + 1) / 2 ))}
DPA="--tensor-parallel-size 2 --data-parallel-size 2 --expert-parallel-size 2 --enable-dp-attention --enable-dp-lm-head \
 --enable-dp-attention-local-control-broadcast --load-balance-method ${PD_LB:-follow_bootstrap_room} --mem-fraction-static 0.85"
pd_start p0 prefill $PG $PP $PN $PB $PE $DPA --chunked-prefill-size 65536 --swa-prefix-tails 12288 \
  --schedule-policy shortest-prefill-first --max-running-requests $PD_MR_P --cuda-graph-max-bs-decode 128 ${PD_P_EXTRA---mem-fraction-static 0.55 --swa-prefix-tails 2048}
if [ "${PD_STAGGER:-1}" = 1 ]; then
  for i in $(seq 1 240); do grep -aq "Uvicorn running" "$RUN/p0/server.log" 2>/dev/null && break
    docker inspect -f '{{.State.Running}}' "yihou-dsv41-$TAG-p0" 2>/dev/null | grep -q true || { say "p0 died during startup"; pd_stop; exit 4; }; sleep 15; done
  say "p0 HTTP up; starting D"
fi
DPA_D=$DPA; [ "${PD_D_NO_DPLMHEAD:-0}" = 1 ] && DPA_D=${DPA/--enable-dp-lm-head /}
pd_start d0 decode $DG $DP $DN $DB $DE $DPA_D --swa-prefix-tails 12288 --max-running-requests $PD_MR_D \
  --cuda-graph-max-bs-decode $PD_GBS_D ${PD_D_EXTRA---mem-fraction-static 0.55 --swa-prefix-tails 0}
pd_wait_all; pd_router; pd_smoke
if [ "${PD_NO_POINT:-0}" = 1 ]; then say "PD_NO_POINT=1: servers left running (stop by name: ${PD_NAMES[*]})"; exit 0; fi
for c in ${PD_POINTS:-$CONC}; do PT_TAG=$TAG-c$c pd_point "$c" 2; done
pd_stop; say "done"
