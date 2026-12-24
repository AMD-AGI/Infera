#!/bin/bash
# Continuous NFS sync of every campaign's Forge results (user rule 12-03: node-local results must survive node loss).
# INSIDE a root container with $FR and $NS mounted (the monitor container, or its own). Every 60 s it checks each engine's
# HEAD; on a new commit, and every SYNC_FULL_S (600) regardless, it writes to $NS/live/<op>/:
#   <op>.bundle (base..HEAD), patches/*.patch + LOG.txt + BASE.txt (base SHA + tree), remeasure.log (this op's lines),
#   state/ (small files < 5 MB of the run dir: phase, anchor, ws gate/spec, forge_experiments minus analysis/aiter_cache;
#   Forge's transient lane worktrees forge-lanes-* and *.probe_scratch skipped: 3-4 GB of small files each)
# Overwrites / adds only; deletes nothing (never on NFS). usage: ctr_sync.sh [once]
set -uo pipefail
: "${FR:?}"; : "${NS:?}"
L=$NS/live; mkdir -p "$L"
G() { git -c safe.directory='*' -C "$@"; }
declare -A last
sync_op() {   # sync_op OP
  local op=$1 R=$FR/runs/$1 E=$FR/runs/$1/engine D=$L/$1
  [ -d "$E/.git" ] || return 0
  mkdir -p "$D/patches" "$D/state"
  local base head; base=$(G "$E" rev-list --max-parents=0 HEAD | tail -1); head=$(G "$E" rev-parse HEAD)
  if [ "$base" != "$head" ]; then
    G "$E" bundle create "$D/$op.bundle.tmp" "$base..HEAD" >/dev/null 2>&1 && mv -f "$D/$op.bundle.tmp" "$D/$op.bundle"
    G "$E" format-patch -q -o "$D/patches" "$base..HEAD"
  fi
  G "$E" log --format='%h %ad %s' --date=iso "$base..HEAD" > "$D/patches/LOG.txt"
  printf 'base %s\nbase_tree %s\nhead %s\nsynced %s\n' "$base" "$(G "$E" rev-parse "$base^{tree}")" "$head" \
    "$(date -u +%FT%TZ)" > "$D/BASE.txt"
  grep -a " $op " "$NS/remeasure/REMEASURE.log" > "$D/remeasure.log" 2>/dev/null || true
  (cd "$R" && { find . \( -path ./engine -o -name 'forge-lanes-*' -o -name '*.probe_scratch' \) -prune -o -type f -size -5M -print
                 find ./engine/forge_experiments -type f -size -5M -not -path '*/aiter_cache/*' \
                   -not -path '*/forge_experiments/analysis/*' 2>/dev/null; } | tar -cf - -T - 2>/dev/null) \
    | tar -xf - -C "$D/state" 2>/dev/null
  last[$op]=$head
  echo "$(date -u +%FT%TZ) synced $op head ${head:0:10}" >> "$L/SYNC.log"
}
t_full=0
while :; do
  full=0; [ $((SECONDS - t_full)) -ge "${SYNC_FULL_S:-600}" ] && { full=1; t_full=$SECONDS; }
  for R in "$FR"/runs/dsv41_*_decode; do
    op=$(basename "$R"); E=$R/engine
    [ -d "$E/.git" ] || continue
    h=$(G "$E" rev-parse HEAD 2>/dev/null) || continue
    if [ "$full" = 1 ] || [ "${last[$op]:-}" != "$h" ]; then sync_op "$op"; fi
  done
  [ "${1:-}" = once ] && break
  sleep 60
done
