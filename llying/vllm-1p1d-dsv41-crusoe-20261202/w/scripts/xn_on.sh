#!/usr/bin/env bash
# xn_on.sh NODE CMD...: run CMD (joined into one string, parsed once by bash, exactly like `ssh NODE "CMD"`) on NODE of
# THIS two-node job (P8D8, run_queue_xn.sbatch). The local node runs it directly; another node through
# `srun -N1 -n1 -w NODE --overlap` (spur compute nodes have no ssh between them; M0 job 402294 used the same call).
# Used as the kit's SSH_CMD (common.sh on(): `$SSH_CMD "$h" "$*"`) by scripts/cluster_xn.sh and by pipeline_xn.sh.
#   XN_ON_TIMEOUT (5400 s): bound of one remote call (background watchers pass a larger one). stdin is /dev/null, so
#   a call started in the background never steals the caller's terminal / pipe.
#   XN_B_JOBID (unset): cross-QOS pair mode (scripts/xn_pair.sh): the other node is reached through that job's allocation.
n=${1:?node}; shift
c="$*"
if [[ "$n" == "$(hostname -s)" || "$n" == localhost ]]; then
    exec bash -c "$c" < /dev/null
fi
: "${SLURM_JOB_ID:?xn_on.sh runs inside the two-node job (srun --overlap needs the allocation)}"
if [[ -n "${XN_B_JOBID:-}" ]]; then
    # Cross-QOS pair (scripts/xn_pair.sh, 12-11): the other node belongs to the holder job XN_B_JOBID, not to this job.
    # SLURM_JOB_ID / SLURM_JOBID name it too, so the remote command (node_ok, memprep) counts that job as its own.
    exec timeout -k 30 "${XN_ON_TIMEOUT:-5400}" env SLURM_JOB_ID="$XN_B_JOBID" SLURM_JOBID="$XN_B_JOBID" \
        srun --jobid "$XN_B_JOBID" -N1 -n1 -w "$n" --overlap bash -c "$c" < /dev/null
fi
exec timeout -k 30 "${XN_ON_TIMEOUT:-5400}" srun -N1 -n1 -w "$n" --overlap bash -c "$c" < /dev/null
