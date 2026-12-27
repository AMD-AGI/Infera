#!/usr/bin/env bash
OWNER_TAG=${OWNER_TAG:-wiki-artifact}   # owner tag: container prefix, docker label, path guard
# Copy this kit to a host directory the node's docker daemon can read, with the provenance run_decode.sh records
# (git HEAD + uncommitted diff of the kit, since the copy has no .git). Usage: sync_kit.sh [host:]${LOCAL_SCRATCH:?}/.../kit_t3
# Staging files are overwritten in place under ${LOCAL_TMP:?}/t3_sync (nothing is deleted).
set -euo pipefail
DEST=${1:?usage: sync_kit.sh [host:]/path/with/${OWNER_TAG}/kit}
case "$DEST" in *"${OWNER_TAG}"*) ;; *) echo "destination must be under a ${OWNER_TAG} dir" >&2; exit 2;; esac
KIT_ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
STAGE=${LOCAL_TMP:?}/t3_sync
mkdir -p "$STAGE"
git -C "$KIT_ROOT" rev-parse HEAD > "$STAGE/GIT_HEAD" 2>/dev/null || echo unknown > "$STAGE/GIT_HEAD"
{ git -C "$KIT_ROOT" diff --binary -- . ; git -C "$KIT_ROOT" ls-files --others --exclude-standard -- . | sed 's/^/untracked: /'; } > "$STAGE/CODE_DIFF" 2>/dev/null || true
rsync -a --exclude research --exclude __pycache__ "$KIT_ROOT/" "$DEST/"
rsync -a "$STAGE/GIT_HEAD" "$STAGE/CODE_DIFF" "$DEST/"
echo "synced $KIT_ROOT -> $DEST"
