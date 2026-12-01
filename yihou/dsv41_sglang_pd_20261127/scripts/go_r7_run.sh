#!/bin/bash
# Round 7 per-node runner: stage model + image if needed, then the go_r7.sh role (own bin7 dir: separate from earlier rounds). Usage: go_r7_run.sh <main|r1|r2> <job>
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119
M=/mnt/m2m_nobackup/yihou/dsv41_llying_repro/models/DeepSeek-V4.1-Flash
IMG=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111
mkdir -p /mnt/m2m_nobackup/yihou/dsv41_sgl
[ -f "$M/.complete" ] || bash /shared_nfs/yihou/dsv41_vllm_pd_20261119/llying_repro/w/scripts/stage_model.sh
docker image inspect $IMG > /dev/null 2>&1 || docker pull $IMG > /dev/null 2>&1
[ -f "$M/.complete" ] || { echo "$(date -u +%FT%TZ) go_r7_run: model not staged"; exit 1; }
# Run from node-local copies: a script replaced on NFS mid-run gave "Stale file handle" and killed the main launcher (2026-11-28).
L=/mnt/m2m_nobackup/yihou/dsv41_sgl/bin7; mkdir -p "$L"
cp $N/ws/scripts/sgl/s3_pd_lib.sh $N/ws/scripts/sgl/s3_pd_x.sh $N/runs/chain/go_r7.sh "$L/"
echo "$(date -u +%FT%TZ) go_r7_run $1: start"
# IPs come from runs/chain/r7.ips (IP_A=.. IP_B=.. IP_C=.. IP_D=..), written at grant time; A = main (v3-055, oai).
. $N/runs/chain/r7.ips
# Winner P flags for this round (full PD_P_EXTRA, must include --mem-fraction-static 0.85 --swa-prefix-tails 2048); default if absent.
[ -s $N/runs/chain/r7.pextra ] && export PD_P_EXTRA="$(cat $N/runs/chain/r7.pextra)" && echo "$(date -u +%FT%TZ) PD_P_EXTRA=$PD_P_EXTRA"
IP_A=${IP_A:?} IP_B=${IP_B:?} IP_C=${IP_C:?} IP_D=${IP_D:?} S_LOCAL=$L bash $L/go_r7.sh "$1" "$2"
echo "$(date -u +%FT%TZ) go_r7_run $1: done"
