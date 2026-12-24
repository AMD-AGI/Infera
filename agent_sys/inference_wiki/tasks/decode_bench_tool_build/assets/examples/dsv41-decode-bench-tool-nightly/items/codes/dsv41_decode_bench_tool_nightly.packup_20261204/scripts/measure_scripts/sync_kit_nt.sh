#!/usr/bin/env bash
OWNER_TAG=${OWNER_TAG:-wiki-artifact}   # owner tag: container prefix, docker label, path guard
# Build the node-side kit layout the original scripts expect (KIT/{common,sglang_inproc/{tool3_spec_step,tool2_perop,presets}})
# from measure/{common,tool3_nt,tool2_nt,presets}. Usage: sync_kit_nt.sh <node> [${LOCAL_SCRATCH:?}/dsv41_decode_kf/kit]. Deletes nothing.
set -euo pipefail
NODE=${1:?node}; DEST=${2:-${LOCAL_SCRATCH:?}/dsv41_decode_kf/kit}
case "$DEST" in *"${OWNER_TAG}"*) ;; *) echo "DEST must be under a ${OWNER_TAG} dir" >&2; exit 2;; esac
M=$(cd "$(dirname "$0")/.." && pwd)
STAGE=${LOCAL_TMP:?}/dsv41_measure_sync; mkdir -p "$STAGE"
git -C "$M" rev-parse HEAD > "$STAGE/GIT_HEAD" 2>/dev/null || echo unknown > "$STAGE/GIT_HEAD"
{ git -C "$M" diff --binary -- . ; git -C "$M" ls-files --others --exclude-standard -- . | sed 's/^/untracked: /'; } > "$STAGE/CODE_DIFF" 2>/dev/null || true
ssh "$NODE" "mkdir -p $DEST/sglang_inproc/presets"
X=(--exclude __pycache__ --exclude '*.pyc')
rsync -a "${X[@]}" "$M/common/" "$NODE:$DEST/common/"
rsync -a "${X[@]}" "$M/tool3_nt/" "$NODE:$DEST/sglang_inproc/tool3_spec_step/"
rsync -a "${X[@]}" "$M/tool2_nt/" "$NODE:$DEST/sglang_inproc/tool2_perop/"
rsync -a "$M/presets/" "$NODE:$DEST/sglang_inproc/presets/"
rsync -a "$M/presets/dsv41_nt_d.env" "$NODE:$DEST/sglang_inproc/presets/dsv41.env"   # name the create_container scripts read
rsync -a "$STAGE/GIT_HEAD" "$STAGE/CODE_DIFF" "$NODE:$DEST/"
echo "synced $M -> $NODE:$DEST"
