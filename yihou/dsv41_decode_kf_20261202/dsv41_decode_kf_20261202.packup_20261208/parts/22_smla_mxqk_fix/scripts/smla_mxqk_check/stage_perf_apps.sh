#!/usr/bin/env bash
# Stage the kit for an openai node: the kit plus two AKLR tree archives (PR #512 head 061ebd0e3 via git archive; the F1
# worktree's files as they are, uncommitted) to a NEW dir on /perf_apps. Dev host, CPU only. Never overwrites.
# usage: bash stage_perf_apps.sh [AKLR clone (default /var/tmp/yihou/aklr_pr/gemm/AKLR)] [F1 worktree
#        (default /var/tmp/yihou/smla_gap_20261208/AKLR_f1)]. prints KITN=<dir>. Deletes nothing.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
AKLR=${1:-/var/tmp/yihou/aklr_pr/gemm/AKLR}; F1=${2:-/var/tmp/yihou/smla_gap_20261208/AKLR_f1}
PR=061ebd0e3
DST=/perf_apps/yihou/dsv41_decode_kf/mxqk_kit_$(date -u +%Y%m%d-%H%M%S)
case "$DST" in /perf_apps/yihou/*) ;; *) echo "refusing DST $DST"; exit 1 ;; esac
[ -e "$DST" ] && { echo "$DST exists; refusing"; exit 1; }
FULL=$(git -C "$AKLR" rev-parse "$PR^{commit}")
[ "$(git -C "$F1" rev-parse HEAD)" = "$FULL" ] || { echo "F1 worktree is not based on $PR"; exit 1; }
ls "$F1"/aklr/plugins/sglang/layers/sparse_mla/impls/triton/dsv4_sparse_decode_*/8d623d38592987e3.json > /dev/null
(cd "$HERE" && sha256sum -c --quiet SOURCES.sha256)
mkdir -p "$DST/kit"
(cd "$HERE" && tar -cf - --exclude='*__pycache__*' --exclude=./dryrun .) | tar -xf - -C "$DST/kit"
git -C "$AKLR" archive --format=tar.gz "$FULL" aklr pyproject.toml > "$DST/aklr_pr_061ebd0e3.tgz"
(cd "$F1" && tar -czf "$DST/aklr_f1.tgz" --exclude='__pycache__' aklr pyproject.toml)
(cd "$F1" && git diff --cached -M "$FULL") > "$DST/aklr_f1.diff"
echo "$FULL" > "$DST/AKLR_PR_COMMIT"
(cd "$DST" && sha256sum aklr_pr_061ebd0e3.tgz aklr_f1.tgz aklr_f1.diff > archives.sha256)
echo "staged: KITN=$DST"
echo "on the node: mkdir -p /data/yihou/dsv41_mxqk && cp $DST/kit/launch_oai.sh /data/yihou/dsv41_mxqk/launch_oai_\$(date -u +%H%M%S).sh"
