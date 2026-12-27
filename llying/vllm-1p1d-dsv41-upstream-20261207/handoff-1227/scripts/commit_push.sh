#!/usr/bin/env bash
# commit_push.sh "message": mirror w/ into the repo, commit everything under llying/ (signed, with the trailer), rebase on
# the remote and push (retries the rebase + push 3 times; never forces). Order matters: commit before pull --rebase.
set -u
msg=${1:?message}
bash /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/sync_repo_cr.sh
cd /shared_nfs/liyingli/vllm-pd-dpsk/opt || exit 1
git add -A llying/
git diff --cached --quiet || git commit -s -q -m "$msg

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
for i in 1 2 3; do
    git pull --rebase -q origin dev/pd_opt/vllm_dsv41_agentx && git push -q origin HEAD:dev/pd_opt/vllm_dsv41_agentx && { git log --oneline -1; exit 0; }
    sleep 5
done
echo "push FAILED"; exit 1
