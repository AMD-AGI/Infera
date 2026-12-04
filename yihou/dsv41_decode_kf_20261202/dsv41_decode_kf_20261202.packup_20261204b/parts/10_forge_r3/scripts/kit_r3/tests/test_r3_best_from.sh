#!/bin/bash
# Round 3 CPU check (forge2 12-04): for each op, seal a ws copy, prep_engine, apply_best with BEST_FROM = the round-2
# final pack and ROUND=3, then compare the engine tree (minus workset / Forge dirs) with the round-2 HEAD rebuild
# (ab_overlay6/root/src/<run>, blob-chain verified). Also: indexer data/idx symlink survives prep_engine as a link.
# Works in a fresh dir under kit_r3/local_test/. Deletes nothing.
set -uo pipefail
KIT=$(cd "$(dirname "$0")/.." && pwd); FORGE=$(dirname "$KIT")
T=$KIT/local_test/r3_best_$(date -u +%Y%m%dT%H%M%S); mkdir -p "$T"
PFW=$HOME/.claude/skills/agent-sys-kernel-forge/scripts/workset/prepare_forge_workspace.py
BEST_FROM=${BEST_FROM_LOCAL:-$FORGE/final_r2_20261203/forge_status_consolidated/final_r2_20261203}; ROUND=3
ROOT=$FORGE/ab_overlay6/root/src
fails=0; ok() { if [ "$1" = 0 ]; then echo "PASS $2"; else echo "FAIL $2"; fails=$((fails + 1)); fi; }
phase() { :; }
eval "$(sed -n '/^apply_best() {/,/^}/p' "$KIT/node/ctr_role.sh")"
for OP in dsv41_mhc_boundary_decode dsv41_sparse_mla_decode dsv41_mxfp8_gemm_decode dsv41_moe_experts_decode dsv41_indexer_decode; do
  W=$T/$OP; mkdir -p "$W"; cp -a "$KIT/stage/ws_$OP" "$W/ws"
  if [ "$OP" = dsv41_indexer_decode ]; then mkdir -p "$W/kfcap" "$W/ws/operators/$OP/data"; ln -s "$W/kfcap" "$W/ws/operators/$OP/data/idx"; fi
  python3 "$KIT/build/make_ws.py" seal "$W/ws" --gate 20 --anchor test >/dev/null; ok $? "$OP seal"
  bash "$KIT/node/prep_engine.sh" "$KIT/stage/engine_$OP" "$W/ws" "$W/engine" "$OP" "$PFW" 20 >/dev/null; ok $? "$OP prep_engine"
  apply_best "$OP" "$W/engine" > "$W/apply.log" 2>&1; ok $? "$OP apply_best ($(tail -1 "$W/apply.log" | cut -c1-90))"
  git -C "$W/engine" log -1 --format=%s | grep -q "^round-3 start: $OP round-2 best"; ok $? "$OP start commit labelled round-3"
  mkdir -p "$W/head"; git -C "$W/engine" archive HEAD | tar -x -C "$W/head"
  diff -rq -x .infera_forge_workset -x forge_experiments -x .gitignore -x COMMIT -x __pycache__ "$ROOT/$OP" "$W/head" > "$W/diff.txt" 2>&1
  ok $? "$OP engine HEAD tree == round-2 HEAD rebuild ($(wc -l < "$W/diff.txt") diff lines)"
  if [ "$OP" = dsv41_indexer_decode ]; then
    [ -L "$W/engine/.infera_forge_workset/operators/$OP/data/idx" ]; ok $? "$OP data/idx is a symlink in the engine"
    [ "$(git -C "$W/engine" ls-files -s ".infera_forge_workset/operators/$OP/data/idx" | cut -c1-6)" = 120000 ]; ok $? "$OP git tracks data/idx as a link"
  fi
done
echo; echo "$fails failure(s); scratch $T"
