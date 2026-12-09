#!/usr/bin/env bash
# vLLM pre-commit on the files each upstream PR changes (the GitHub workflow waits for maintainer approval).
set -uo pipefail
U=/perf_apps/liyingli/bench_agentx/upstream
W=/perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127
O=$W/results/precommit-$(date -u +%m%d%H%M); mkdir -p "$O"
export PATH=$HOME/.local/bin:$PATH PRE_COMMIT_HOME=$W/cache/pre-commit SKIP=signoff-commit
echo "$(date -u +%T) $(hostname -s) nproc=$(nproc)" | tee "$O/summary.txt"
for item in ${ITEMS:-71125:vllm-fork13-main 71277:vllm-fork15-main 71278:vllm-fork16-main 69616:vllm-69616}; do
    pr=${item%%:*}; wt=$U/${item#*:}
    base=$(git -C "$wt" -c gc.auto=0 merge-base HEAD origin/main)
    files=$(git -C "$wt" -c gc.auto=0 diff --name-only --diff-filter=ACMR "$base" HEAD | tr '\n' ' ')
    (cd "$wt" && uvx pre-commit run --files $files) > "$O/$pr.log" 2>&1
    rc=$?
    echo "#$pr rc=$rc files=$(echo $files | wc -w) $(grep -E 'Failed|Passed' "$O/$pr.log" | grep -c Passed) passed, failed: $(grep -B0 'Failed$' "$O/$pr.log" | sed 's/\.\.\..*//' | tr '\n' ';')" | tee -a "$O/summary.txt"
done
