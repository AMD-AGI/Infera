#!/bin/bash
# s3_pd_2p1d4_8g (2026-12-09, gap kit kit_force_v3) = s3_pd_2p1d4_8k + PD_BEFORE_STOP: if set, "bash $PD_BEFORE_STOP <run dir> <tag>"
# runs after the last point and before pd_stop (calib_finalize.sh: the profiler writes its traces while D is idle).
# s3_pd_2p1d4_8k (2026-12-04, AKLR e2e) = s3_pd_2p1d4_8a sourcing lib8k. Engine flags unchanged (SGLang 0.5.23 @297e54fd has --attn-dp-size).
# s3_pd_2p1d4_8a (2026-12-02, aklr-e2e) = s3_pd_2p1d4_8 ad19122f sourcing lib8a + optional PD_CHECK script (functional chats + AKLR trace grep) after the smoke.
# s3_pd_2p1d4_8 (2026-12-01 12:00Z) = s3_pd_2p1d4_7.sh for SGLang 1.0 (nightly): --enable-dp-attention was removed (server_args.py REMOVED_FLAGS) -> "--attn-dp-size N" replaces "--data-parallel-size N --enable-dp-attention" (same DP-attention layout; dp-size stays 1).
# s3_pd_2p1d4_7 (2026-12-01) = s3_pd_2p1d4_6.sh sourcing lib7 (PD_ROUTER_KIND=sglrouter for nightly images).
# s3_pd_2p1d4_6 (2026-12-01 03:55Z, user main line "2P1D p2d4" on openai) = s3_pd_npnd6.sh 2755bf1c with ND fixed to one decode engine
# on 4 GPUs: P0 TP2 DPA2 on 0,1 / P1 TP2 DPA2 on 2,3 / D0 TP4 DPA4 EP4 on 4,5,6,7 (D layout as s3_pd_c_2p2d4.sh). lib6 (PD_RT_ENV).
# Score denominator PD_GPUS = 8. Usage (on the node): s3_pd_2p1d4_6.sh <tag> <conc-for-sizing>; PD_POINTS="a b c" for several points.
source "$(dirname "$0")/s3_pd_lib8k.sh"
export PD_RT_PORT=8000 PD_RT_PROM=29000 PD_GPUS=8
export PD_PORTS="6100 6300 6200 17500 17700 17600 28998 28996 28999 26789 26791 26790"
pd_init "$1"; CONC=${2:?conc}
PD_MR_P=${PD_MR_P:-256}; PD_MR_D=${PD_MR_D:-$CONC}; PD_GBS_D=${PD_GBS_D:-$(( (CONC + 3) / 4 ))}
LB="--load-balance-method ${PD_LB:-follow_bootstrap_room}"
DPAX="--enable-dp-lm-head --enable-dp-attention-local-control-broadcast $LB --mem-fraction-static 0.85"
say "2P1D-D4: P0 0,1 / P1 2,3 / D0 4,5,6,7 (TP4 DPA4), denominator $PD_GPUS, ib=$PD_IB"
pd_start p0 prefill 0,1 6100 17500 28998 26789 --tensor-parallel-size 2 --attn-dp-size 2 --expert-parallel-size 2 $DPAX \
  --chunked-prefill-size 65536 --swa-prefix-tails 12288 --schedule-policy shortest-prefill-first --max-running-requests $PD_MR_P \
  --cuda-graph-max-bs-decode 128 ${PD_P_EXTRA---mem-fraction-static 0.55 --swa-prefix-tails 2048}
pd_start p1 prefill 2,3 6300 17700 28996 26791 --tensor-parallel-size 2 --attn-dp-size 2 --expert-parallel-size 2 $DPAX \
  --chunked-prefill-size 65536 --swa-prefix-tails 12288 --schedule-policy shortest-prefill-first --max-running-requests $PD_MR_P \
  --cuda-graph-max-bs-decode 128 ${PD_P_EXTRA---mem-fraction-static 0.55 --swa-prefix-tails 2048}
pd_start d0 decode 4,5,6,7 6200 17600 28999 26790 --tensor-parallel-size 4 --attn-dp-size 4 --expert-parallel-size 4 $DPAX \
  --swa-prefix-tails 12288 --max-running-requests $PD_MR_D --cuda-graph-max-bs-decode $PD_GBS_D \
  ${PD_D_EXTRA---mem-fraction-static 0.55 --swa-prefix-tails 0}
pd_wait_all; pd_router; pd_smoke; [ -n "${PD_CHECK:-}" ] && bash "$PD_CHECK" "$RUN" "$PD_RT_PORT" >> "$RUN/s3.log" 2>&1
for c in ${PD_POINTS-$CONC}; do PT_TAG=$TAG-c$c pd_point "$c" 2; done
[ -n "${PD_BEFORE_STOP:-}" ] && { say "before-stop hook $PD_BEFORE_STOP"; bash "$PD_BEFORE_STOP" "$RUN" "$TAG" >> "$RUN/s3.log" 2>&1; say "before-stop hook rc=$?"; }
pd_stop; say "done"
