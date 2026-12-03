#!/usr/bin/env bash
# Snapshot the kit, configs, scripts and small results into the Infera report directory and commit them:
# commit -> pull --rebase -> push (in that order). Large artefacts stay in the work directory.
#   sync_report.sh "commit subject"
set -uo pipefail
W=/home/liyingli/bench_agentx/sglang-main-20261203
REPO=/shared_nfs/liyingli/sglang-pd-glm/infera
D=$REPO/llying/sglang-main-rebaseline-20261203
msg=${1:-"llying: sglang-main re-baseline: progress"}
mkdir -p "$D/kit" "$D/config" "$D/scripts" "$D/image" "$D/results" "$D/mooncake-5584-test"
rsync -a --exclude kf_overlay --exclude patches --exclude aiter_csv "$W/kit/" "$D/kit/"
rsync -a "$W/config/" "$D/config/"
rsync -a "$W/scripts/" "$D/scripts/"
rsync -a --include='Dockerfile.main' --include='*.sh' --include='*.diff' --include='*.txt' --include='*.log' --exclude='*' "$W/image/" "$D/image/"
# results: summaries, score rows, configs, small json; no engine logs, no AIPerf artefacts
rsync -a --prune-empty-dirs --include='*/' --include='summary.txt' --include='score-row.md' --include='*.env' \
    --include='kfd_evictions.txt' --include='smoke.log' --include='eval.log' --exclude='*' "$W/results/" "$D/results/"
T=/shared_nfs/liyingli/upstream-prs/mooncake-5584-test
rsync -a --include='*.sh' --include='*.sbatch' --exclude='*' "$T/" "$D/mooncake-5584-test/"
rsync -a --prune-empty-dirs --include='*/' --include='summary.txt' --include='versions.txt' --include='image.txt' \
    --include='*.log' --exclude='build-*/**' --exclude='src/**' --exclude='*' "$T/results/" "$D/mooncake-5584-test/results/" 2>/dev/null
rsync -a --include='summary.txt' --include='*/' --include='image.txt' --include='rocm10-image.txt' --exclude='*' \
    --prune-empty-dirs --exclude='build-*/**' --exclude='src/**' "$T/builds/" "$D/mooncake-5584-test/builds/" 2>/dev/null
cd "$REPO" || exit 1
git add "$D"
git diff --cached --quiet && { echo "nothing to commit"; exit 0; }
git commit -q -s -m "$msg" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || exit 1
git pull -q --rebase origin dev/pd_opt/vllm_glm52_agentx && git push -q origin dev/pd_opt/vllm_glm52_agentx
git log -1 --format='%h %s'
