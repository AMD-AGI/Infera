#!/usr/bin/env bash
# try_merge.sh WORKTREE REF... (12-25): merges each ref in order into the worktree's branch. A clean merge is kept; a
# conflicting one is listed and aborted, and the next ref is tried. Git only, for the login node.
set -u
WT=$1; shift; cd "$WT" || exit 1
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "worktree not clean"; exit 1; }
G="git -c gc.auto=0 -c maintenance.auto=false -c user.name=liyingli -c user.email=liyingli@amd.com"
for r in "$@"; do
  if $G merge --no-ff -q -m "exp: merge $r $(git rev-parse --short=10 "$r")" "$r" > /dev/null 2>&1; then
    echo "OK       $r -> $(git rev-parse --short=10 HEAD)"
  else
    echo "CONFLICT $r: $(git diff --name-only --diff-filter=U | tr '\n' ' ')"
    git merge --abort || { echo "abort failed for $r"; exit 1; }
  fi
done
