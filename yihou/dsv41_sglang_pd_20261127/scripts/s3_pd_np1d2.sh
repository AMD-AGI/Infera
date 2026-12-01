#!/bin/bash
# s3_pd_np1d2.sh = s3_pd_np1d.sh (82db763c) + PD_D_NO_DPLMHEAD=1 (drop --enable-dp-lm-head on D only).
# SGLang PD NP1D on one 8-GPU node (2026-11-30, user: verify the prefill-bound verdict by adding prefill): PD_NP prefill engines (1..3),
# each TP2 DPA2 on its own GPU pair (P0 0,1 / P1 2,3 / P2 4,5), one decode TP2 DPA2 on GPUs 6,7. Router: all P engines (cache_aware,
# dp-aware) + the D. Same engine args as s3_pd_p2d2r.sh (lib3). Score denominator PD_GPUS = 2*NP + 2.
# Usage (on the node): PD_NP=<1|2|3> s3_pd_np1d.sh <tag> <conc>
source "$(dirname "$0")/s3_pd_lib3.sh"
NP=${PD_NP:-3}
export PD_RT_PORT=8000 PD_RT_PROM=29000 PD_GPUS=$((2 * NP + 2))
export PD_PORTS="6100 6300 6500 6200 17500 17700 17900 17600 28998 28996 28994 28999 26789 26791 26793 26790"
pd_init "$1"; CONC=${2:?conc}
PD_MR_P=${PD_MR_P:-256}; PD_MR_D=${PD_MR_D:-$CONC}; PD_GBS_D=${PD_GBS_D:-$(( (CONC + 1) / 2 ))}
DPA="--tensor-parallel-size 2 --data-parallel-size 2 --expert-parallel-size 2 --enable-dp-attention --enable-dp-lm-head \
 --enable-dp-attention-local-control-broadcast --load-balance-method ${PD_LB:-follow_bootstrap_room} --mem-fraction-static 0.85"
say "NP1D: NP=$NP P pairs, D gpus 6,7, denominator $PD_GPUS, ib=$PD_IB"
PG=("0,1" "2,3" "4,5"); PP=(6100 6300 6500); PN=(17500 17700 17900); PB=(28998 28996 28994); PE=(26789 26791 26793)
for ((i = 0; i < NP; i++)); do
  pd_start p$i prefill ${PG[$i]} ${PP[$i]} ${PN[$i]} ${PB[$i]} ${PE[$i]} $DPA --chunked-prefill-size 65536 --swa-prefix-tails 12288 \
    --schedule-policy shortest-prefill-first --max-running-requests $PD_MR_P --cuda-graph-max-bs-decode 128 ${PD_P_EXTRA---mem-fraction-static 0.55 --swa-prefix-tails 2048}
done
DPA_D=$DPA; [ "${PD_D_NO_DPLMHEAD:-0}" = 1 ] && DPA_D=${DPA/--enable-dp-lm-head /}
pd_start d0 decode 6,7 6200 17600 28999 26790 $DPA_D --swa-prefix-tails 12288 --max-running-requests $PD_MR_D \
  --cuda-graph-max-bs-decode $PD_GBS_D ${PD_D_EXTRA---mem-fraction-static 0.55 --swa-prefix-tails 0}
pd_wait_all; pd_router; pd_smoke
for c in ${PD_POINTS:-$CONC}; do PT_TAG=$TAG-c$c pd_point "$c" 2; done
pd_stop; say "done"
