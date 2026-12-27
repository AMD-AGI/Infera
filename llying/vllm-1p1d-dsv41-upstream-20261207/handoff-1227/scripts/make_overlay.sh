#!/usr/bin/env bash
# make_overlay.sh NAME BASE HEAD (12-14, login node, git only): the overlay of a PR branch for pr_ab*.sh. For every file
# under vllm/ that differs between BASE (the nightly's vLLM commit) and HEAD (the branch, which merged BASE), write
#   w-up/overlay/NAME/pr/vllm_<path under vllm/ with / -> _>    the branch's file
#   w-up/overlay/NAME/base/<same name>                           BASE's file (absent when the branch adds the file)
# plus SOURCE (commits) and files.txt (PR_FILES for the spec). Tests and CI files are not part of an overlay.
set -euo pipefail
NAME=$1 BASE=$2 HEAD=$3
R=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/vllm
O=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/$NAME
[[ -e $O ]] && { echo "$O exists" >&2; exit 1; }
mkdir -p "$O/pr" "$O/base"
: > "$O/files.txt"
git -C "$R" diff --name-status --no-renames "$BASE" "$HEAD" -- vllm/ | while read -r st path; do
    rel=${path#vllm/}; n=vllm_${rel//\//_}
    [[ $st == D ]] && { echo "deleted by the branch: $path (not supported)" >&2; exit 1; }
    git -C "$R" show "$HEAD:$path" > "$O/pr/$n"
    [[ $st == M ]] && git -C "$R" show "$BASE:$path" > "$O/base/$n"
    echo "$rel" >> "$O/files.txt"
done
{ echo "base $(git -C "$R" rev-parse "$BASE") ($(git -C "$R" log -1 --format=%s "$BASE"))"
  echo "head $(git -C "$R" rev-parse "$HEAD") ($(git -C "$R" log -1 --format=%s "$HEAD"))"; } > "$O/SOURCE"
echo "$NAME: $(wc -l < "$O/files.txt") files"; sed 's/^/  /' "$O/files.txt"
