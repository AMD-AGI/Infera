#!/usr/bin/env bash
# sync_repo.sh "commit message": copy the AUS work (log, analysis, ported scripts, new arms / instr, packed runs) into
# the Infera checkout under llying/vllm-1p1d-dsv41-aus-20261129/ on branch dev/pd_opt/vllm_dsv41_agentx, commit, push.
set -euo pipefail
B=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129
R=$B/repo; D=$R/llying/vllm-1p1d-dsv41-aus-20261129
mkdir -p $D/{analysis,scripts,arms,instr,raw,unit-tests}
# LOG.zh-CN.md is shared with the crusoe session (12-02): never overwrite it; AUS writes LOG-AUS-1202.zh-CN.md.
cp $B/LOG-AUS-1202.zh-CN.md $D/; cp $B/HANDOFF-other-cluster.zh-CN.md $D/ 2>/dev/null || true
cp $B/analysis/*.md $D/analysis/
cp $B/w/logs/summary.log $D/summary.log
# The whole ported tree is small text; .so build outputs stay out.
rsync -a --exclude '*.so' --exclude '__pycache__' $B/w/scripts/ $D/scripts/
rsync -a $B/w/arms/ $D/arms/
rsync -a --exclude '*.so' --exclude '__pycache__' $B/w/instr/ $D/instr/
for t in mchunk f8g d8d; do [ -d $B/w/logs/$t ] && rsync -a --include "*/" --include "*.log" --exclude "*" $B/w/logs/$t/ $D/unit-tests/$t/; done
for p in $B/w/packed/*/; do rsync -a --exclude '*.so' "$p" "$D/raw/$(basename "$p")/"; done
cd $R
git add llying/vllm-1p1d-dsv41-aus-20261129
git diff --cached --quiet && { echo "nothing to commit"; exit 0; }
git commit -q -s -m "$1" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
# Another cluster's session also pushes to this branch (12-02): rebase onto it first, never force; retry on a race.
for i in 1 2 3; do
  git pull -q --rebase git@github.com:AMD-AGI/Infera.git dev/pd_opt/vllm_dsv41_agentx || { git rebase --abort 2>/dev/null; echo "rebase failed"; exit 1; }
  git push -q git@github.com:AMD-AGI/Infera.git HEAD:dev/pd_opt/vllm_dsv41_agentx && break
  sleep 10
done
git log --oneline -1
