#!/usr/bin/env bash
# xn_on.sh NODE CMD...: run CMD (joined into one string, parsed once by bash, exactly like `ssh NODE "CMD"`) on NODE of
# THIS two-node job (P8D8, run_queue_xn.sbatch). The local node runs it directly; another node through
# `srun -N1 -n1 -w NODE --overlap` (spur compute nodes have no ssh between them; M0 job 402294 used the same call).
# Used as the kit's SSH_CMD (common.sh on(): `$SSH_CMD "$h" "$*"`) by scripts/cluster_xn.sh and by pipeline_xn.sh.
#   XN_ON_TIMEOUT (5400 s): bound of one remote call (background watchers pass a larger one). stdin is /dev/null, so
#   a call started in the background never steals the caller's terminal / pipe.
n=${1:?node}; shift
c="$*"
if [[ "$n" == "$(hostname -s)" || "$n" == localhost ]]; then
    exec bash -c "$c" < /dev/null
fi
: "${SLURM_JOB_ID:?xn_on.sh runs inside the two-node job (srun --overlap needs the allocation)}"
exec timeout -k 30 "${XN_ON_TIMEOUT:-5400}" srun -N1 -n1 -w "$n" --overlap --quiet bash -c "$c" < /dev/null
