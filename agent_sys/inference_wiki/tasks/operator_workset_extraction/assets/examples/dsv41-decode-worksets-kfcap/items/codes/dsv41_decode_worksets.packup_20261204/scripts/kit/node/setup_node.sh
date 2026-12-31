#!/bin/bash
# ON a fresh the scheduler cluster MI355X node (host side, via `${NODE_EXEC} <job> bash $NK/kit/node/setup_node.sh`, runs as your user):
# check docker/GPUs/disk, make sure the image is present, copy the kit + Hyperloom/AKLR sources from NFS to node-local
# disk, then install Forge (venv over the image's python) + the Claude CLI inside the image and run the preflight.
# Idempotent (re-run is cheap). Deletes nothing. Never prints the gateway env file.
# usage: setup_node.sh [--dry-run]       (--dry-run: print the plan and check files only; no docker, no copies)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=kit.env
. "$HERE/kit.env"
DRY=""; [ "${1:-}" = "--dry-run" ] && DRY=1
say() { echo "[setup $(date -u +%H:%M:%SZ)] $*"; }
run() { if [ -n "$DRY" ]; then echo "DRY: $*"; else "$@"; fi; }
for p in "$FR" "$NS" "$NK"; do case "$p" in *maintainer*) ;; *) echo "path without maintainer: $p" >&2; exit 2;; esac; done

say "host $(hostname) uid $(id -u) FR=$FR NK=$NK NS=$NS image=$IMG KB_OPTION=$KB_OPTION"
for f in kit/node/kit.env kit/node/ctr_setup.sh kit/node/ctr_role.sh kit/stage src/aklr/.git src/hyperloom/.git \
         skill/scripts/workset/prepare_forge_workspace.py; do
  [ -e "$NK/$f" ] || { echo "MISSING on NFS: $NK/$f (run launch_all.sh stage first)" >&2; exit 2; }
done
[ -f "$NK/kit/node/setup_node.sh" ] && say "kit on NFS: $(cat "$NK/kit/KIT_VERSION" 2>/dev/null || echo unversioned)"

if [ -z "$DRY" ]; then
  docker ps >/dev/null 2>&1 || { echo "docker ps fails for uid $(id -u) on $(hostname) (socket mode?)" >&2; exit 3; }
  ng=$(rocm-smi --showproductname 2>/dev/null | grep -c "Card Series" || true)
  say "GPUs visible: $ng"
  [ "${ng:-0}" -ge 8 ] || say "WARN: expected 8 GPUs"
  mkdir -p "$FR" || exit 3
  df -h "$FR" | tail -1
  if ! docker image inspect "$IMG" >/dev/null 2>&1; then
    say "image absent: docker pull $IMG (can take 10-20 min)"
    docker pull "$IMG" > /dev/null || { echo "docker pull failed" >&2; exit 3; }
  fi
  iid=$(docker image inspect --format '{{.Id}}' "$IMG")
  case "$iid" in "$IMG_ID_PREFIX"*) say "image id $iid";; *) say "WARN image id $iid != recorded $IMG_ID_PREFIX...";; esac
  [ -f "$ENVF" ] || { echo "gateway env file missing: $ENVF (0600; see CHECKLIST.md 'secrets')" >&2; exit 4; }
  [ "$(stat -c %a "$ENVF")" = 600 ] || { echo "gateway env file must be mode 0600: $ENVF" >&2; exit 4; }
fi

run mkdir -p "$FR"/{kit,src,skill,home,tmp,cache,runs,remeasure,state,gpuburn_scratch,kfcap} "$NS"
# node-local copies (no --delete: a re-run only adds/updates)
run rsync -a --exclude __pycache__ "$NK/kit/" "$FR/kit/"
run rsync -a "$NK/src/" "$FR/src/"
run rsync -a "$NK/skill/" "$FR/skill/"
if [ "$KB_OPTION" = B ]; then
  [ -d "$NK/src_fallback" ] || { echo "KB_OPTION=B needs $NK/src_fallback (launch_all.sh stage with KB_OPTION=B)" >&2; exit 2; }
  run rsync -a "$NK/src_fallback/" "$FR/src_fallback/"
fi

RG=$(getent group render | cut -d: -f3)
DOCKER=(docker run --rm --name "$CTR_PREFIX-setup" --network host $([ "$CTR_USER" = root ] || echo --user "$(id -u):$(id -g)") -e IS_SANDBOX=1 --group-add video
        ${RG:+--group-add "$RG"} --env-file "$ENVF" -e HOME="$FR/home" -e TMPDIR="$FR/tmp" -e FR="$FR"
        -e KB_OPTION="$KB_OPTION" -e KB_REL="$KB_REL" -e FORGE_MODEL="$FORGE_MODEL" -e PYTHONDONTWRITEBYTECODE=1
        -v "$FR:$FR" --entrypoint bash "$IMG" "$FR/kit/node/ctr_setup.sh")
if [ -n "$DRY" ]; then
  echo "DRY: ${DOCKER[*]}"
  exit 0
fi
docker inspect "$CTR_PREFIX-setup" >/dev/null 2>&1 && { echo "a setup container is already running" >&2; exit 5; }
"${DOCKER[@]}" 2>&1 | tee "$FR/state/setup.log"
rc=${PIPESTATUS[0]}
{ echo "setup rc=$rc $(date -u +%FT%TZ) host=$(hostname)"; tail -25 "$FR/state/setup.log"; } > "$NS/setup.txt"
say "setup rc=$rc (summary: $NS/setup.txt)"
exit "$rc"
