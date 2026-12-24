#!/usr/bin/env bash
# Copy this kit to a host directory the node's docker daemon can read, with the provenance run_decode.sh records
# (git HEAD + uncommitted diff of the kit, since the copy has no .git). Usage: sync_kit.sh [host:]/local-disk/wiki-artifact/.../kit_v3
# Staging files are overwritten in place under ${SYNC_STAGE:?set a dedicated sync staging directory} (nothing is deleted).
set -euo pipefail
DEST=${1:?usage: sync_kit.sh [host:]/path/with/wiki-artifact/kit}
case "$DEST" in *wiki-artifact*) ;; *) echo "destination must be under a wiki-artifact dir" >&2; exit 2;; esac
KIT_ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
STAGE=${SYNC_STAGE:?set a dedicated sync staging directory}
mkdir -p "$STAGE"
git -C "$KIT_ROOT" rev-parse HEAD > "$STAGE/GIT_HEAD" 2>/dev/null || echo unknown > "$STAGE/GIT_HEAD"
{ git -C "$KIT_ROOT" diff --binary -- . ; git -C "$KIT_ROOT" ls-files --others --exclude-standard -- . | sed 's/^/untracked: /'; } > "$STAGE/CODE_DIFF" 2>/dev/null || true
rsync -a --exclude research --exclude __pycache__ "$KIT_ROOT/" "$DEST/"
rsync -a "$STAGE/GIT_HEAD" "$STAGE/CODE_DIFF" "$DEST/"
echo "synced $KIT_ROOT -> $DEST"
