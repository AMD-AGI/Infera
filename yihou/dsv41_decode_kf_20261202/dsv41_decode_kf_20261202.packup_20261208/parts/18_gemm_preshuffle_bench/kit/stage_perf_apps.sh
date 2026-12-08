#!/usr/bin/env bash
# Stage the kit for an openai node: copy it plus an AKLR 600448ee5 tree archive to a NEW directory on /perf_apps
# (shared with the openai nodes). Runs on the dev host, CPU only. Never overwrites: the destination must not exist.
# usage: bash stage_perf_apps.sh [AKLR checkout (default /var/tmp/yihou/aklr_pr/gemm/AKLR)]
# prints: KITN=<staged dir>. Deletes nothing.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
AKLR=${1:-/var/tmp/yihou/aklr_pr/gemm/AKLR}
AKLR_COMMIT=600448ee5
DST=/perf_apps/yihou/dsv41_decode_kf/gemmps_kit_$(date -u +%Y%m%d-%H%M%S)
case "$DST" in /perf_apps/yihou/*) ;; *) echo "refusing DST $DST"; exit 1 ;; esac
[ -e "$DST" ] && { echo "$DST exists; refusing to overwrite"; exit 1; }
git -C "$AKLR" cat-file -e "${AKLR_COMMIT}^{commit}" || { echo "AKLR commit $AKLR_COMMIT not in $AKLR"; exit 1; }
FULL=$(git -C "$AKLR" rev-parse "$AKLR_COMMIT")
mkdir -p "$DST/kit"
(cd "$HERE" && tar -cf - --exclude=./results --exclude='*__pycache__*' --exclude=./dryrun .) | tar -xf - -C "$DST/kit"
git -C "$AKLR" archive --format=tar.gz "$FULL" aklr pyproject.toml > "$DST/aklr_600448ee5.tgz"
echo "$FULL" > "$DST/AKLR_COMMIT"
(cd "$DST" && sha256sum aklr_600448ee5.tgz > aklr.sha256)
(cd "$DST/kit" && sha256sum -c --quiet inputs/SOURCES.sha256)
echo "staged: KITN=$DST"
echo "on the node: mkdir -p /data/yihou/dsv41_gemmps && cp $DST/kit/launch_oai.sh /data/yihou/dsv41_gemmps/launch_oai_\$(date -u +%H%M%S).sh"
