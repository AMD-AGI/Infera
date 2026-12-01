#!/bin/bash
# Round 4 per-node runner: stage model + image if needed, then the go_r4.sh role. Usage: go_r5_run.sh <main|r1|r2> <job>
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119
M=/mnt/m2m_nobackup/yihou/dsv41_llying_repro/models/DeepSeek-V4.1-Flash
IMG=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111
mkdir -p /mnt/m2m_nobackup/yihou/dsv41_sgl
[ -f "$M/.complete" ] || bash /shared_nfs/yihou/dsv41_vllm_pd_20261119/llying_repro/w/scripts/stage_model.sh
docker image inspect $IMG > /dev/null 2>&1 || docker pull $IMG > /dev/null 2>&1
[ -f "$M/.complete" ] || { echo "$(date -u +%FT%TZ) go_r5_run: model not staged"; exit 1; }
# Run from node-local copies: a script replaced on NFS mid-run gave "Stale file handle" and killed the main launcher (2026-11-28).
L=/mnt/m2m_nobackup/yihou/dsv41_sgl/bin; mkdir -p "$L"
cp $N/ws/scripts/sgl/s3_pd_lib.sh $N/ws/scripts/sgl/s3_pd_x.sh $N/runs/chain/go_r5.sh "$L/"
echo "$(date -u +%FT%TZ) go_r5_run $1: start"
IP_A=10.245.149.93 IP_B=10.245.149.42 IP_C=10.245.155.20 S_LOCAL=$L bash $L/go_r5.sh "$1" "$2"
echo "$(date -u +%FT%TZ) go_r5_run $1: done"
