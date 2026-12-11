#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-xp
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gres gpu:8
#SBATCH --exclusive
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w/logs/job-%j.out
# One half of a cross-QOS two-node pair (12-11, opt-in; needs the user's approval before use -- see scripts/xn_pair.sh):
# XN_PAIR_ROLE=a (node A: prefill side, runs run_queue_xn.sbatch once paired) or b (node B: decode side, a holder that keeps
# its allocation and lets job a run steps on it with `srun --jobid <this job> -w <node> --overlap`). Rendezvous, waiting
# limit (XN_PAIR_WAIT_MIN, 35 min), bounded resubmission and the exact submit commands: scripts/xn_pair.sh header.
#   cd /shared_nfs/liyingli/vllm-pd-dpsk/w && bash scripts/xn_pair.sh submit <QUEUE> amd-agentx:amd-agentx-qos amd-hyperloom:amd-hyperloom-qos
W=/shared_nfs/liyingli/vllm-pd-dpsk/w
cd "$W" || { echo "node $(hostname -s) does not see $W"; exit 0; }
source scripts/env.sh
JOB=$SLURM_JOB_ID
echo "== $(ts) job $JOB ($SLURM_JOB_NAME, ${SLURM_JOB_ACCOUNT:-?}/${SLURM_JOB_QOS:-?}, pair resubmission ${XN_PAIR_RESUB:-0}) node $(hostname -s): role ${XN_PAIR_ROLE:-?} QUEUE=${QUEUE:-}"
case ${XN_PAIR_ROLE:-} in a|b) ;; *) echo "== XN_PAIR_ROLE must be a or b; ending the job"; exit 0 ;; esac
[[ -n "${QUEUE:-}" && -d $W/queue/$QUEUE ]] || { echo "== no queue dir queue/${QUEUE:-}; ending the job"; exit 0; }
# a frozen copy (editing scripts/xn_pair.sh never changes this job's rendezvous)
cp scripts/xn_pair.sh "logs/job-$JOB-xn_pair.sh" || { echo "== cannot copy scripts/xn_pair.sh"; exit 0; }
bash "logs/job-$JOB-xn_pair.sh" "$XN_PAIR_ROLE"
echo "== $(ts) xn_pair.sh $XN_PAIR_ROLE ended (rc $?)"
exit 0
