#!/bin/bash
# Round 3 cross-node, 2nd main run on -219 (rewritten 15:25Z): P8D4 on 12 GPUs. s4x (P12D4) showed the single D running ~530
# reqs at ~23k tok/s gen (single-node P4D4: ~150 reqs, ~13k), i.e. D absorbs ~1.8x; P8D4 tests whether 2x prefill per D lifts
# per-GPU throughput. Reuses d0 left running on -021; stops -021's p2 by name first. Points c768 then c1024 FAST, PD_GPUS=12.
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; S=$N/ws/scripts/sgl
IP_A=10.245.149.93; IP_B=10.245.145.196
until grep -q "go_r3x main: done" $N/runs/chain/r3x-main.log 2>/dev/null; do sleep 15; done
touch $N/runs/chain/r3y.stop_p2   # picked up by go_r3y_b.sh on -021 (stops p2 by exact name)
until [ -f $N/runs/chain/r3y.p2_stopped ]; do sleep 5; done
env PD_GEM=1 PD_BOUNDED_REPLAY=1 PD_PIDHOST=0 PD_PID_OFFSET_p1=30000 PD_STAGGER=0 PD_MODE=fast PD_XFER=mooncake PD_IB=ionic_2 \
  PD_MC_DISABLE_HIP=1 PD_MR_P=512 PD_GPUS=12 PD_POINTS="768 1024" PD_D_ENV=SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000 \
  SPUR_JOB_ID=332823 ROLE=main X_WAIT_FILE=$N/runs/chain/r3x.remote_up PD_HOST_IP=$IP_A \
  X_ENGINES="p0:prefill:0,1,2,3:6100:17500:28998:26789 p1:prefill:4,5,6,7:6300:17700:28996:26791" \
  PD_REMOTE_DECODE="http://$IP_B:6200" PD_REMOTE_METRICS="http://$IP_B:6200/metrics" \
  bash $S/s3_pd_x.sh s4y-p8d4-c768c1024f 1024
echo "$(date -u +%FT%TZ) go_r3y main: done"
