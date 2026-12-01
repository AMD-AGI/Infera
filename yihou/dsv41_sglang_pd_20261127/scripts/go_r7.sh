#!/bin/bash
# Round 7 (from go_r5.sh): 4-node P24D8 (P:D 3:1) OFFICIAL 3600 s, points c2048 then c2560, PD_GPUS=32.
# Single variable vs s6-p16d8 c2048 (222,254.9): 2 more P engines on a 4th node D (p4 GPUs 0-3, p5 GPUs 4-7). Probe interval default.
# (crusoe manager idle-releases a node whose GPUs stay <=10% for 30 min; D GPUs read ~0% through client warmup).
#   A (main):    p0 GPUs 0-3, p1 GPUs 4-7, router, client
#   B (remote1): p2 GPUs 0-3, d0 GPUs 4-7
#   C (remote2): p3 GPUs 0-3, d1 GPUs 4-7
#   D (remote3): p4 GPUs 0-3, p5 GPUs 4-7
# Fill IP_A/IP_B/IP_C and job ids at grant time (ens3 addresses; check HTTP reachability + same ionic_2 rail family first).
# Untuned a8w4, GEM 0.85, bounded replay, P MR 512; D sized for c1536 (MR 1536, graph bs 384/rank). Points c1024, c1536 FAST, PD_GPUS=24.
set -u
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; S=${S_LOCAL:-$N/ws/scripts/sgl}
IP_A=${IP_A:?}; IP_B=${IP_B:?}; IP_C=${IP_C:?}; IP_D=${IP_D:?}; ROLE=${1:?main|r1|r2|r3}; JOB=${2:?job}
TAG=s8-p24d8
COMMON=(PD_GEM=1 PD_BOUNDED_REPLAY=1 PD_PIDHOST=0 PD_PID_OFFSET_p1=30000 PD_PID_OFFSET_d0=30000 PD_PID_OFFSET_d1=30000 PD_PID_OFFSET_p5=30000
  PD_STAGGER=0 PD_MODE=official PD_XFER=mooncake PD_IB=ionic_2 PD_MC_DISABLE_HIP=1 PD_MR_P=512 PD_MR_D=1024 PD_GBS_D=256
  PD_GPUS=32 PD_POINTS="2048 2560" PD_D_ENV=SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000 SPUR_JOB_ID=$JOB)
case "$ROLE" in
  r1) env "${COMMON[@]}" ROLE=remote PD_HOST_IP=$IP_B \
        X_ENGINES="p2:prefill:0,1,2,3:6500:17900:28994:26793 d0:decode:4,5,6,7:6200:17600:28999:26790" \
        bash $S/s3_pd_x.sh ${TAG}-b 2048 && touch $N/runs/chain/r7.b_up ;;
  r2) env "${COMMON[@]}" ROLE=remote PD_HOST_IP=$IP_C \
        X_ENGINES="p3:prefill:0,1,2,3:6700:18100:28992:26795 d1:decode:4,5,6,7:6400:17800:28997:26792" \
        bash $S/s3_pd_x.sh ${TAG}-c 2048 && touch $N/runs/chain/r7.c_up ;;
  r3) env "${COMMON[@]}" ROLE=remote PD_HOST_IP=$IP_D \
        X_ENGINES="p4:prefill:0,1,2,3:6100:17500:28998:26789 p5:prefill:4,5,6,7:6300:17700:28996:26791" \
        bash $S/s3_pd_x.sh ${TAG}-d 2048 && touch $N/runs/chain/r7.d_up ;;
  main)
    # s3_pd_x starts A's own engines first, then waits for both remote markers (keeps A's GPUs busy during the wait).
    env "${COMMON[@]}" ROLE=main X_WAIT_FILE="$N/runs/chain/r7.b_up $N/runs/chain/r7.c_up $N/runs/chain/r7.d_up" PD_HOST_IP=$IP_A \
      X_ENGINES="p0:prefill:0,1,2,3:6100:17500:28998:26789 p1:prefill:4,5,6,7:6300:17700:28996:26791" \
      PD_REMOTE_PREFILL="http://$IP_B:6500 28994;http://$IP_C:6700 28992;http://$IP_D:6100 28998;http://$IP_D:6300 28996" \
      PD_REMOTE_DECODE="http://$IP_B:6200;http://$IP_C:6400" \
      PD_REMOTE_METRICS="http://$IP_B:6500/metrics,http://$IP_B:6200/metrics,http://$IP_C:6700/metrics,http://$IP_C:6400/metrics,http://$IP_D:6100/metrics,http://$IP_D:6300/metrics" \
      bash $S/s3_pd_x.sh $TAG 2048 ;;
esac
