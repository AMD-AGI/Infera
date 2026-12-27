#!/bin/bash
# Build one campaign's engine git checkout: stage engine sources + the SEALED workset as .infera_forge_workset (the
# generated driver measures <workset>/../<entry> only under that name: notes N3), Forge-owned excludes, baseline commit.
# usage: prep_engine.sh STAGE_ENGINE_DIR SEALED_WS_DIR ENGINE_OUT OP PREPARE_FORGE_WORKSPACE_PY GATE_DB
# Refuses an existing ENGINE_OUT. Deletes nothing.
set -euo pipefail
SE=${1:?}; WS=${2:?}; E=${3:?}; OP=${4:?}; PFW=${5:?}; GATE=${6:?}
[ -e "$E" ] && { echo "exists: $E" >&2; exit 2; }
cp -a "$SE" "$E"
cp -a "$WS" "$E/.infera_forge_workset"
git -C "$E" init -q
git -C "$E" config user.name wiki-artifact
git -C "$E" config user.email wiki-artifact@example.invalid
git -C "$E" config commit.gpgsign false
python3 "$PFW" --workspace "$E" --operator "$OP"
printf '__pycache__/\n*.pyc\n*.log\n' >> "$E/.git/info/exclude"
git -C "$E" add -A
git -C "$E" commit -q -m "baseline: $OP (image sglang 5d521f0d2a / aiter 581579ab) + sealed workset (gate $GATE dB)"
git -C "$E" checkout -q -b "forge/$OP"
echo "$E $(git -C "$E" rev-parse --short HEAD) $(git -C "$E" ls-files | wc -l) files"
