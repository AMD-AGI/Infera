#!/usr/bin/env bash
# Replays deploy/docker/Dockerfile.vllm-main.dsv41's PR layer locally (login node, git only): a worktree at BASE, then
# every manifest line's commits cherry-picked in order, each checked to be on its PR head (refs/pr/N, fetched
# beforehand) or fork branch (refs/remotes/fork/<branch>). Prints the resulting tree, which the image's /opt/vllm
# must match (scripts/build_ex_image.sbatch EXPECT_TREE).
#   BASE=<vllm commit> bash scripts/sim_vllm_prs.sh MANIFEST [WORKTREE]
set -eu
R=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/vllm
M=$(readlink -f "$1")
WT=${2:-/shared_nfs/liyingli/vllm-pd-dpsk/src/up/sim-vllm-prs}
BASE=${BASE:?BASE=<vllm commit>}
git -C $R worktree remove --force "$WT" 2>/dev/null || true
rm -rf "$WT"
git -C $R worktree add -q --detach "$WT" "$BASE"
cd "$WT"
while read -r pr commits; do
    case "$pr" in
        *:*) ref="refs/remotes/fork/${pr#*:}" ;;
        *) ref="refs/pr/$pr" ;;
    esac
    for c in $commits; do
        m=""
        case "$c" in *@m2) c="${c%@m2}"; m="-m 2" ;; esac
        git merge-base --is-ancestor "$c" "$ref" || { echo "NOT ON HEAD: $c is not on $pr ($ref)"; exit 1; }
        if ! git -c user.name=sim -c user.email=sim@localhost cherry-pick -x $m "$c" > /dev/null 2> "$WT.err"; then
            echo "FAIL: PR $pr $c ($(git log -1 --format=%s "$c"))"
            git status --short | grep -E '^(UU|AA|DU|UD|AU|UA) ' || cat "$WT.err"
            exit 1
        fi
        echo "applied $pr $(git log -1 --format='%h %s' HEAD | cut -c1-110)"
    done
done < <(sed 's/#.*//' "$M" | grep -v '^\s*$')
echo "OK: $(git rev-list --count "$BASE"..HEAD) commits, head $(git rev-parse --short HEAD), tree $(git rev-parse HEAD^{tree})"
if git diff --name-only "$BASE" HEAD | grep -qE '^(csrc/|cmake/|CMakeLists.txt)'; then echo "native code changed"; else echo "no native code changes"; fi
