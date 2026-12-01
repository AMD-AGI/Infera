#!/bin/bash
# Round 6 (from go_r5.sh): A/B of SGLANG_FAILED_SESSION_PROBE_INTERVAL_S=2 on P engines (default 30), 3-node P16D8 c1536 FAST.
# Same-node baseline: s5-p16d8 c1536 FAST 203,533.8 (same 3 nodes, round 4). Single variable: PD_P_ENV.
# (crusoe manager idle-releases a node whose GPUs stay <=10% for 30 min; D GPUs read ~0% through client warmup).
#   A (main):    p0 GPUs 0-3, p1 GPUs 4-7, router, client
#   B (remote1): p2 GPUs 0-3, d0 GPUs 4-7
#   C (remote2): p3 GPUs 0-3, d1 GPUs 4-7
# Fill IP_A/IP_B/IP_C and job ids at grant time (ens3 addresses; check HTTP reachability + same ionic_2 rail family first).
# Untuned a8w4, GEM 0.85, bounded replay, P MR 512; D sized for c1536 (MR 1536, graph bs 384/rank). Points c1024, c1536 FAST, PD_GPUS=24.
set -u
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; S=${S_LOCAL:-$N/ws/scripts/sgl}
IP_A=${IP_A:?}; IP_B=${IP_B:?}; IP_C=${IP_C:?}; ROLE=${1:?main|r1|r2}; JOB=${2:?job}
TAG=s7-p16d8-pr2
COMMON=(PD_GEM=1 PD_BOUNDED_REPLAY=1 PD_PIDHOST=0 PD_PID_OFFSET_p1=30000 PD_PID_OFFSET_d0=30000 PD_PID_OFFSET_d1=30000
  PD_STAGGER=0 PD_MODE=fast PD_XFER=mooncake PD_IB=ionic_2 PD_MC_DISABLE_HIP=1 PD_MR_P=512 PD_MR_D=1024 PD_GBS_D=256
  PD_GPUS=24 PD_POINTS="1536" PD_P_ENV=SGLANG_FAILED_SESSION_PROBE_INTERVAL_S=2 PD_D_ENV=SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000 SPUR_JOB_ID=$JOB)
case "$ROLE" in
  r1) env "${COMMON[@]}" ROLE=remote PD_HOST_IP=$IP_B \
        X_ENGINES="p2:prefill:0,1,2,3:6500:17900:28994:26793 d0:decode:4,5,6,7:6200:17600:28999:26790" \
        bash $S/s3_pd_x.sh ${TAG}-b 1536 && touch $N/runs/chain/r6.b_up ;;
  r2) env "${COMMON[@]}" ROLE=remote PD_HOST_IP=$IP_C \
        X_ENGINES="p3:prefill:0,1,2,3:6700:18100:28992:26795 d1:decode:4,5,6,7:6400:17800:28997:26792" \
        bash $S/s3_pd_x.sh ${TAG}-c 1536 && touch $N/runs/chain/r6.c_up ;;
  main)
    # s3_pd_x starts A's own engines first, then waits for both remote markers (keeps A's GPUs busy during the wait).
    env "${COMMON[@]}" ROLE=main X_WAIT_FILE="$N/runs/chain/r6.b_up $N/runs/chain/r6.c_up" PD_HOST_IP=$IP_A \
      X_ENGINES="p0:prefill:0,1,2,3:6100:17500:28998:26789 p1:prefill:4,5,6,7:6300:17700:28996:26791" \
      PD_REMOTE_PREFILL="http://$IP_B:6500 28994;http://$IP_C:6700 28992" \
      PD_REMOTE_DECODE="http://$IP_B:6200;http://$IP_C:6400" \
      PD_REMOTE_METRICS="http://$IP_B:6500/metrics,http://$IP_B:6200/metrics,http://$IP_C:6700/metrics,http://$IP_C:6400/metrics" \
      bash $S/s3_pd_x.sh $TAG 1536 ;;
esac
