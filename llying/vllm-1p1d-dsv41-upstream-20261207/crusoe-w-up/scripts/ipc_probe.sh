#!/usr/bin/env bash
# ipc_probe.sh RUN (crusoe, 12-14): two containers of the nightly image on this job's 4 GPUs, each a 2-rank NCCL
# all_reduce (torch.distributed, mp.spawn), the second started while the first holds its communicator. pr_ab5.sh's
# second arm died at 07:44 / 07:46 in ncclCommInitRank with `hipIpcGetMemHandle failed: invalid argument` while the
# first arm was up; both containers ran in their own PID namespaces, so their worker PIDs were identical (as on AUS
# 12-13 16:46 with a shared PID namespace off). Two modes, one after the other:
#   same   : B as A (identical PIDs)
#   offset : B forks PID_OFFSET short-lived processes before python starts (its PIDs differ from A's)
# Output: logs/ipc-probe/RUN/{same,offset}-{A,B}.log and an "ipc-probe" line per mode in summary.log.
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up; source $W/scripts/env.sh
RUN=$1
IMG=${PROBE_IMG:-vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8}
PID_OFFSET=${PID_OFFSET:-10000}
LD=$W/logs/ipc-probe/$RUN; mkdir -p $LD && chmod 777 $LD
say() { echo "$(ts) ipc-probe $RUN: $*" | tee -a $W/logs/summary.log; }
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
docker image inspect $IMG >/dev/null 2>&1 || { say "image $IMG missing"; exit 2; }
IFS=, read -r g0 g1 g2 g3 <<< "${AB_GPUS:-0,1,2,3}"
cat > $LD/nccl_probe.py <<'EOF'
import os, sys, time
import torch, torch.distributed as dist, torch.multiprocessing as mp

def work(rank, port, hold):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    x = torch.ones(1 << 20, device="cuda")
    dist.all_reduce(x)
    torch.cuda.synchronize()
    print(f"rank {rank} pid {os.getpid()} all_reduce ok: {x[0].item()}", flush=True)
    time.sleep(hold)
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(work, args=(int(sys.argv[1]), int(sys.argv[2])), nprocs=2)
EOF
ctr() {  # ctr NAME GPUS PORT HOLD OFFSET
  docker run -d --name lyl-dsv41-ab-probe-$1 --network=host --shm-size=16G --device=/dev/kfd --device=/dev/dri \
    "${gids[@]}" --cap-add=SYS_PTRACE --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
    -e HIP_VISIBLE_DEVICES=$2 -e CUDA_VISIBLE_DEVICES=$2 -e NCCL_DEBUG=WARN -v $LD:/probe:ro --entrypoint bash $IMG \
    -c 'for ((i = 0; i < $4; i++)); do ( : ); done; exec python3 /probe/nccl_probe.py "$2" "$3"' _ $1 $3 $4 $5 >/dev/null
}
docker rm -f lyl-dsv41-ab-probe-A lyl-dsv41-ab-probe-B >/dev/null 2>&1
for mode in same offset; do
  off=0; [ $mode = offset ] && off=$PID_OFFSET
  ctr A $g0,$g1 29950 90 0 || { say "$mode: docker run A failed"; exit 1; }
  sleep 30
  ctr B $g2,$g3 29951 0 $off || { say "$mode: docker run B failed"; docker rm -f lyl-dsv41-ab-probe-A >/dev/null; exit 1; }
  rcB=$(timeout 300 docker wait lyl-dsv41-ab-probe-B); rcA=$(timeout 300 docker wait lyl-dsv41-ab-probe-A)
  docker logs lyl-dsv41-ab-probe-A > $LD/$mode-A.log 2>&1; docker logs lyl-dsv41-ab-probe-B > $LD/$mode-B.log 2>&1
  docker rm -f lyl-dsv41-ab-probe-A lyl-dsv41-ab-probe-B >/dev/null 2>&1
  say "$mode (B PID offset $off): A rc=${rcA:-timeout} [$(grep -ac 'all_reduce ok' $LD/$mode-A.log) ok, pids $(grep -ao 'pid [0-9]*' $LD/$mode-A.log | awk '{print $2}' | tr '\n' ' ')], B rc=${rcB:-timeout} [$(grep -ac 'all_reduce ok' $LD/$mode-B.log) ok, pids $(grep -ao 'pid [0-9]*' $LD/$mode-B.log | awk '{print $2}' | tr '\n' ' ')] $(grep -aho 'hipIpcGetMemHandle failed[^\"]*' $LD/$mode-B.log | head -1 | cut -c1-80)"
done
