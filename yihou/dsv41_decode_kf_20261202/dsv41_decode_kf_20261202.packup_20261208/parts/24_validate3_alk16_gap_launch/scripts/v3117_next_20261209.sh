#!/bin/bash
# After validate3 on v3-117 ends (DONE/STOP or container gone): copy results to NFS, then launch the overlay idx4 arm (rid 16).
set -u
R=~/.claude/skills/machine-pool/scripts/spur_remote.sh
until timeout 60 $R 'spur exec 399723 bash -c "ls /mnt/m2m_nobackup/yihou/aklr_node/results_gap_20261209/validate3/DONE /mnt/m2m_nobackup/yihou/aklr_node/results_gap_20261209/validate3/STOP 2>/dev/null; docker ps --format {{.Names}} | grep -c mxqk-v3"' 2>/dev/null | grep -qE "DONE|STOP|^0$"; do sleep 30; done
echo "VALIDATE_END $(date -u +%FT%TZ)"
timeout 120 $R 'spur exec 399723 bash -c "mkdir -p /shared_nfs/yihou/aklr_node_20261204/gap_20261209_results/v3-117 && cp -r /mnt/m2m_nobackup/yihou/aklr_node/results_gap_20261209/validate3 /shared_nfs/yihou/aklr_node_20261204/gap_20261209_results/v3-117/ && cat /mnt/m2m_nobackup/yihou/aklr_node/results_gap_20261209/validate3/DONE /mnt/m2m_nobackup/yihou/aklr_node/results_gap_20261209/validate3/STOP 2>/dev/null"' 2>&1 | tail -5
K=/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/aklr_force_20261208/kit_force_v2
PASS="FORCE_DRY_OVL" FORCE_DRY_OVL=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx4 timeout 200 bash $K/launch.sh 399723 force_pass.sh 399723 16 "overlay table" 2>&1 | tail -2
echo "OVERLAY_LAUNCHED $(date -u +%FT%TZ)"
