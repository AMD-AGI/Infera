#!/bin/bash
# Round 9: 3-node P16D8 + P HiCache (--enable-hierarchical-cache --hicache-ratio 1.5), FAST 1200 s at c1536 (jobs end 10:35Z; OFFICIAL would not fit).
# Single variable vs s5-p16d8 c1536 FAST 203,533.8 (OFFICIAL best 223,694.9) (same layout counts: 4 P engines + 2 D engines, TP4 DPA4 EP4 each).
# Placement: both D engines on non-preemptible nodes (burst jobs get CANCEL-preempted):
#   A main  (v3-055 oai):    p0 GPUs 0-3, d0 GPUs 4-7, router, client
#   B r1    (v3-158 agentx): p1 GPUs 0-3, d1 GPUs 4-7
#   C r2    (v3-190 burst; v3-168 was preempted):  p2 GPUs 0-3, p3 GPUs 4-7
set -u
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; S=${S_LOCAL:-$N/ws/scripts/sgl}
IP_A=${IP_A:?}; IP_B=${IP_B:?}; IP_C=${IP_C:?}; ROLE=${1:?main|r1|r2}; JOB=${2:?job}
TAG=s10-p16d8-hic
COMMON=(PD_GEM=1 PD_BOUNDED_REPLAY=1 PD_PIDHOST=0 PD_PID_OFFSET_d0=30000 PD_PID_OFFSET_d1=30000 PD_PID_OFFSET_p3=30000
  PD_STAGGER=0 PD_MODE=fast PD_XFER=mooncake PD_IB=ionic_2 PD_MC_DISABLE_HIP=1 PD_MR_P=512 PD_MR_D=1024 PD_GBS_D=256
  PD_GPUS=24 PD_POINTS="1536" PD_D_ENV=SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000 SPUR_JOB_ID=$JOB
  "PD_P_EXTRA=--mem-fraction-static 0.85 --swa-prefix-tails 2048 --enable-hierarchical-cache --hicache-ratio 1.5")
case "$ROLE" in
  r1) env "${COMMON[@]}" ROLE=remote PD_HOST_IP=$IP_B \
        X_ENGINES="p1:prefill:0,1,2,3:6300:17700:28996:26791 d1:decode:4,5,6,7:6400:17800:28997:26792" \
        bash $S/s3_pd_x.sh ${TAG}-b 1536 && touch $N/runs/chain/r9.b_up ;;
  # r2 hosts two P engines: HiCache host register failed at ratio 1.5 x 2 engines (09:00:53Z, same as ratio 3 x 1 engine on v3-168),
  # so ratio 0.75 each keeps the per-node pinned host total equal to one engine at 1.5.
  r2) env "${COMMON[@]}" "PD_P_EXTRA=--mem-fraction-static 0.85 --swa-prefix-tails 2048 --enable-hierarchical-cache --hicache-ratio 0.75" ROLE=remote PD_HOST_IP=$IP_C \
        X_ENGINES="p2:prefill:0,1,2,3:6500:17900:28994:26793 p3:prefill:4,5,6,7:6700:18100:28992:26795" \
        bash $S/s3_pd_x.sh ${TAG}-c 1536 && touch $N/runs/chain/r9.c_up ;;
  main)
    env "${COMMON[@]}" ROLE=main X_WAIT_FILE="$N/runs/chain/r9.b_up $N/runs/chain/r9.c_up" PD_HOST_IP=$IP_A \
      X_ENGINES="p0:prefill:0,1,2,3:6100:17500:28998:26789 d0:decode:4,5,6,7:6200:17600:28999:26790" \
      PD_REMOTE_PREFILL="http://$IP_B:6300 28996;http://$IP_C:6500 28994;http://$IP_C:6700 28992" \
      PD_REMOTE_DECODE="http://$IP_B:6400" \
      PD_REMOTE_METRICS="http://$IP_B:6300/metrics,http://$IP_B:6400/metrics,http://$IP_C:6500/metrics,http://$IP_C:6700/metrics" \
      bash $S/s3_pd_x.sh $TAG 1536 ;;
esac
