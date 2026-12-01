#!/bin/bash
# Round 3 cross-node P12D4 launcher (2026-11-28). Run once per node, each via its own spur job:
#   node B (-021, job 332820):  go_r3x.sh remote   -> d0 (GPUs 0-3) + p2 (GPUs 4-7), left running
#   node A (-219, job 332823):  go_r3x.sh main     -> p0 (0-3) + p1 (4-7) + router + smoke + c768 FAST point, then stop
# Node IPs (ens3, checked 12:35Z; HTTP -021 -> -219:6100 returned 200, ping 0.5 ms). ionic_2 = rail fc01:500 on both nodes.
# Each node waits for its own previous chain (go_r3a) to finish first.
set -u
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; S=$N/ws/scripts/sgl
IP_A=10.245.149.93; IP_B=10.245.145.196
TAGX=s4x-p12d4-c768f
ROLE=${1:?main|remote}
COMMON_ENV=(PD_GEM=1 PD_BOUNDED_REPLAY=1 PD_PIDHOST=0 PD_PID_OFFSET_p1=30000 PD_PID_OFFSET_p2=30000 PD_STAGGER=0 PD_MODE=fast
  PD_XFER=mooncake PD_IB=ionic_2 PD_MC_DISABLE_HIP=1 PD_MR_P=512 PD_GPUS=16 PD_POINTS=768
  PD_D_ENV=SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000)
if [ "$ROLE" = remote ]; then
  until grep -q "go_r3a: all steps done" $N/runs/chain/r3a-v3021.log 2>/dev/null; do sleep 20; done
  env "${COMMON_ENV[@]}" SPUR_JOB_ID=332820 ROLE=remote PD_HOST_IP=$IP_B \
    X_ENGINES="d0:decode:0,1,2,3:6200:17600:28999:26790 p2:prefill:4,5,6,7:6500:17900:28994:26793" \
    bash $S/s3_pd_x.sh ${TAGX}-b 768 && touch $N/runs/chain/r3x.remote_up
else
  until grep -q "go_r3a: all steps done" $N/runs/chain/r3a.log 2>/dev/null; do sleep 20; done
  env "${COMMON_ENV[@]}" SPUR_JOB_ID=332823 ROLE=main X_WAIT_FILE=$N/runs/chain/r3x.remote_up PD_HOST_IP=$IP_A \
    X_ENGINES="p0:prefill:0,1,2,3:6100:17500:28998:26789 p1:prefill:4,5,6,7:6300:17700:28996:26791" \
    PD_REMOTE_PREFILL="http://$IP_B:6500 28994" PD_REMOTE_DECODE="http://$IP_B:6200" \
    PD_REMOTE_METRICS="http://$IP_B:6500/metrics,http://$IP_B:6200/metrics" \
    bash $S/s3_pd_x.sh $TAGX 768
fi
echo "$(date -u +%FT%TZ) go_r3x $ROLE: done"
