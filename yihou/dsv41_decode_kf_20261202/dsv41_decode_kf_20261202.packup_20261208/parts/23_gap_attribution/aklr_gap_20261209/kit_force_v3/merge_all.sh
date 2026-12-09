#!/usr/bin/env bash
echo "force kit (2026-12-08): $0 is disabled here (it would move NFS KIT_LATEST/src/LATEST or the mirror ref local/dsv41-all); use the 12-05 kit" >&2; exit 2
# Runs HERE. Builds the combined AKLR checkout: upstream main + every dsv41-decode-<op> branch merged (--no-ff, in OPS
# order), in a NEW worktree of the local mirror, as local branch local/dsv41-all-<stamp>; then moves local/dsv41-all to it.
# Never pushed (local/ refs are outside stage_src.sh's fork refspec, so --prune never touches them). Conflicts stop the
# script and leave the worktree for a manual resolve (then: git add/commit there and re-run with RESUME=<stamp>).
# Checks: `python -m aklr export check` (CPU) and no duplicate SMALL_POINTS in tests/plugins/sglang/cases.py.
# Round-3 swap: push the new kernels to the op branches (or fetch them), run stage_src.sh (refreshes the mirror), then
# this script, then stage_src.sh again (bundle carries local/dsv41-all), then the same combined pass on the node.
# Usage: merge_all.sh [ops="mhc gemm smla moe indexer"]
set -euo pipefail
L=/var/tmp/yihou/aklr_node; M=$L/mirror; PY=${PY:-/var/tmp/yihou/aklr_pr/mhc/venv/bin/python}
ops=${1:-mhc gemm smla moe indexer}; S=${RESUME:-$(date -u +%Y%m%d-%H%M%S)}; W=$L/merge_wt_$S; B=local/dsv41-all-$S
if [ -z "${RESUME:-}" ]; then
  git -C "$M" worktree add -q --detach "$W" main
  cd "$W"; git config user.name yihou; git config user.email yihou@local.invalid; git checkout -q -b "$B"
  for o in $ops; do
    git merge --no-ff --no-edit "dsv41-decode-$o" > "$W.merge_$o.log" 2>&1 \
      || { echo "CONFLICT merging $o in $W:"; git diff --name-only --diff-filter=U; exit 1; }
    echo "merged $o $(git rev-parse --short "dsv41-decode-$o")"
  done
fi
cd "$W"
PYTHONPATH=$W "$PY" -m aklr export check
PYTHONPATH=$W "$PY" -c "
import collections, tests.plugins.sglang.cases as c
d = [k for k, v in collections.Counter(map(repr, c.SMALL_POINTS)).items() if v > 1]
assert not d, d; print('SMALL_POINTS', len(c.SMALL_POINTS), 'no duplicates')"
git -C "$M" branch -f local/dsv41-all "$B"
echo "local/dsv41-all -> $(git rev-parse --short HEAD) ($B); contract ids:"
git diff --name-only --diff-filter=AM main -- ':(glob)aklr/plugins/**/impls/**/*.json' \
  | while read -r f; do grep -m1 -o '"contract_id": *"[^"]*"' "$f" | sed 's/.*: *"\(.*\)"/\1/'; done | sort | uniq -c
