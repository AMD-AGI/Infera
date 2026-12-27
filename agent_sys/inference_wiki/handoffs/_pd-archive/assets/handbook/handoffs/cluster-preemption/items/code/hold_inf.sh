#!/bin/bash
# Node-hold batch script (desensitized copy of the one used in the GLM-5.2 campaign).
# Hold the allocation for its whole TimeLimit. `exec sleep infinity` (not a fixed sleep) so that a
# later `scontrol update JobId=<id> TimeLimit=...` actually extends the hold: a job ends when its batch
# script exits, and the earlier holder (`sleep 86400`) ended its job at 24 h despite a raised TimeLimit.
# Submit (example; account / partition / QoS are cluster-specific placeholders):
#   sbatch -A <account> -p <partition> -q <reserved-qos> -N1 --gres=gpu:<gpu-type>:8 -c 160 -t 24:00:00 hold_inf.sh
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is)"
echo "ROCR=$ROCR_VISIBLE_DEVICES cpus=$(nproc)"   # ROCR_VISIBLE_DEVICES=-1 / cpus=1 means: no GPUs were granted
exec sleep infinity
