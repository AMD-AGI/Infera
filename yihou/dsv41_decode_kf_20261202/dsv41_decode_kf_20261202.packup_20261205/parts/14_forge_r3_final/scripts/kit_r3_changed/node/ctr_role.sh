#!/bin/bash
# INSIDE the image (detached container started by launch_node.sh; uid of the spur user; one GPU via HIP_VISIBLE_DEVICES).
# usage: ctr_role.sh campaign OP [PREV_OP]   anchor -> seal -> (wait all anchors) -> engine checkout -> stagger -> Forge
#        ctr_role.sh remeasure               independent re-measure of every new engine commit (sealed workset copy)
#        ctr_role.sh monitor                 STATUS.md on NFS every 5 min
# Env from launch_node.sh: FR NS OPS MAX_HOURS FORGE_MODEL ANCHOR_TOL ANCHOR_POLICY STAGGER_MAX_S KB_OPTION KB_REL MODE.
# Deletes nothing; writes only under $FR and $NS.
set -uo pipefail
: "${FR:?}"; : "${NS:?}"; : "${OPS:?}"
export HOME=$FR/home TMPDIR=$FR/tmp PATH=$FR/venv/bin:$FR/home/.local/bin:$PATH PYTHONDONTWRITEBYTECODE=1
export FORGE_PYTHON=$FR/venv/bin/python TRITON_CACHE_DIR=$FR/cache/triton_${HIP_VISIBLE_DEVICES:-x}
K=$FR/kit
git config --global --get-all safe.directory 2>/dev/null | grep -qx "\*" || git config --global --add safe.directory "*"   # root over uid-owned checkouts ($HOME is the kit's own)
if [ "${KB_OPTION:-A}" = B ]; then AK=$FR/src_fallback/aklr; else AK=$FR/src/aklr; fi
export AKLR_KB_ROOT=$AK/${KB_REL:?}
ROLE=${1:?role}
ts() { date -u +%FT%TZ; }
hb() { echo "$(ts) $*" > "$FR/state/heartbeat_$1"; }

is_data_op() { case " ${DATA_OPS:-} " in *" $1 "*) return 0;; *) return 1;; esac; }

stage_data() {   # stage_data OP RUNDIR: wait for the capture run ($KFCAP/DONE), then put its data into the run's ws copy
  local OP=$1 R=$2 t0=$SECONDS kf=${KFCAP:-$FR/kfcap}
  phase "WAIT_DATA $kf/DONE (capture run, CHECKLIST 2b; max ${DATA_WAIT_MAX_S:-28800}s)"
  local alerted=0
  until [ -f "$kf/DONE" ]; do
    [ $((SECONDS - t0)) -lt "${DATA_WAIT_MAX_S:-28800}" ] || { phase "DATA_TIMEOUT"; touch "$R/ANCHOR_FAIL"; return 8; }
    # round 3 incident 12-04: a data op waited 6.5 h unnoticed; shout after WAIT_DATA_ALERT_S (default 15 min)
    if [ "$alerted" = 0 ] && [ $((SECONDS - t0)) -ge "${WAIT_DATA_ALERT_S:-900}" ]; then
      alerted=1
      phase "WAIT_DATA_ALERT: $kf/DONE missing after $((SECONDS - t0)) s; stage the data (kit/round3/r3_node_prep.sh) NOW"
      echo "$(ts) $OP waiting for $kf/DONE for $((SECONDS - t0)) s" >> "$NS/ALERT_WAIT_DATA"
    fi
    sleep 60
  done
  local d=$R/ws/operators/$OP/data
  mkdir -p "$d"
  if [ "$OP" = dsv41_moe_experts_decode ] && [ -f "$kf/routing.pt" ]; then
    # round 2: the converted routing (v2, prefill-filtered) staged from NFS kfcap_v3121 instead of raw route.*.pt
    cp "$kf/routing.pt" "$d/routing.pt"; cp "$kf/routing_stats.md" "$NS/$OP/routing_stats.md" 2>/dev/null || true
  elif [ "$OP" = dsv41_moe_experts_decode ]; then
    python3 "$K/capture/route_convert.py" "$kf" "$d/routing.pt" > "$R/logs/route_convert.log" 2>&1 \
      || { phase "DATA_FAIL route_convert (logs/route_convert.log)"; touch "$R/ANCHOR_FAIL"; return 8; }
    cp "$R/logs/route_convert.log" "$NS/$OP/routing_stats.md"
  else
    ls "$kf"/idx.*.pt >/dev/null 2>&1 || { phase "DATA_FAIL no idx.*.pt chains in $kf"; touch "$R/ANCHOR_FAIL"; return 8; }
    # round 3: data/idx is a SYMLINK to the node-local chains (12-03 17:17Z fix: Forge lanes are cp -a copies of the engine
    # and a git-tracked 53 GB data dir made every lane's git diff time out); git tracks only the link, the seal skips it
    [ -e "$d/idx" ] || ln -s "$kf" "$d/idx"
  fi
  python3 "$K/build/make_ws.py" refresh "$R/ws" > "$R/logs/refresh.log" 2>&1 \
    || { phase "DATA_FAIL refresh: no Forge cases ($(tail -1 "$R/logs/refresh.log"))"; touch "$R/ANCHOR_FAIL"; return 8; }
  phase "DATA staged ($(tail -1 "$R/logs/refresh.log"))"
}

campaign() {
  local OP=$1 PREV=${2:-} R=$FR/runs/$1
  # Forge --gpu N sets HIP_VISIBLE_DEVICES=N for every child (hyperloom cli/options.py --gpu, evaluation/gpu_choice.py
  # pin()): pass the PHYSICAL card. The 11-26 launchers passed --gpu 0 with HIP_VISIBLE_DEVICES=$G (code read; may be
  # behind notes N10, not verified on hardware).
  local GPU=${HIP_VISIBLE_DEVICES:?campaign needs HIP_VISIBLE_DEVICES}
  mkdir -p "$R/logs" "$NS/$OP"
  phase() { echo "$(ts) $*" > "$R/phase.txt"; echo "$(ts) $*" >> "$R/logs/role.log"; cp "$R/phase.txt" "$NS/$OP/phase.txt"; }
  local entry; entry=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["entry"])' \
    "$K/stage/engine_$OP/EDITABLE_SOURCES.json")
  local mode=${MODE:-auto}
  if [ "$mode" = auto ]; then
    [ -f "$R/engine/forge_experiments/run_state.json" ] && mode=resume || mode=fresh
  fi
  if [ "$mode" = fresh ]; then
    if [ ! -f "$R/ANCHOR_PASS" ]; then
      phase "SRCCHECK"
      python3 "$K/node/kfkit.py" srccheck "$K/stage/engine_$OP" > "$R/logs/srccheck.log" 2>&1 \
        || { phase "SRC_FAIL (engine sources != image files; see logs/srccheck.log)"; touch "$R/ANCHOR_FAIL"; return 2; }
      [ -d "$R/ws" ] || cp -a "$K/stage/ws_$OP" "$R/ws"
      if is_data_op "$OP"; then
        stage_data "$OP" "$R" || return $?
      fi
      local aset=full allow_un=0
      [ "$OP" = dsv41_moe_experts_decode ] && aset=secondary    # tool2-like uniform routing = what ws_baseline timed
      [ "$OP" = dsv41_indexer_decode ] && allow_un=1            # no in-model per-call table at the captured L
      phase "ANCHOR correctness (full set, production baseline)"
      "$R/ws/run_correctness.sh" --json "$R/anchor_corr.json" > "$R/logs/anchor_corr.log" 2>&1
      [ -f "$R/anchor_corr.json" ] || { phase "ANCHOR_FAIL (correctness run crashed; logs/anchor_corr.log)"; touch "$R/ANCHOR_FAIL"; return 3; }
      for i in 1 2; do
        phase "ANCHOR performance run $i/2"
        "$R/ws/run_performance.sh" --set "$aset" --json "$R/anchor_perf$i.json" > "$R/logs/anchor_perf$i.log" 2>&1
        [ -f "$R/anchor_perf$i.json" ] || { phase "ANCHOR_FAIL (perf run $i crashed; logs/anchor_perf$i.log)"; touch "$R/ANCHOR_FAIL"; return 3; }
      done
      local tol=${ANCHOR_TOL:-0.10}
      # round 2: ops whose round-1 anchor miss was accepted by the leader (GEMM 0.832, mHC 0.82/0.88; kernels verified
      # identical to the in-model ones) run with the relaxed tolerance instead of a hand override
      case " ${ANCHOR_RELAX_OPS:-} " in *" $OP "*) tol=${ANCHOR_RELAX_TOL:-0.25} ;; esac
      local ceil; ceil=$(python3 -c 'import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))["gate"]["ceiling_db"])' "$R/ws/workset.yaml")
      if python3 "$K/node/kfkit.py" anchor "$OP" "$R/anchor_corr.json" "$R/anchor_perf1.json" "$R/anchor_perf2.json" \
           "$K/anchor/inmodel_us.json" "$ceil" "$tol" "$R/anchor.json" "$allow_un" > "$R/logs/anchor.log" 2>&1; then
        local gate; gate=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["gate_db"])' "$R/anchor.json")
        python3 "$K/build/make_ws.py" seal "$R/ws" --gate "$gate" --anchor "$R/anchor.json" >> "$R/logs/anchor.log" 2>&1
        cp "$R/anchor.json" "$NS/$OP/anchor.json"
        touch "$R/ANCHOR_PASS"
        phase "ANCHOR_PASS gate $gate dB ($(tail -1 "$R/logs/anchor.log"))"
      else
        cp "$R/anchor.json" "$NS/$OP/anchor.json" 2>/dev/null
        touch "$R/ANCHOR_FAIL"
        phase "ANCHOR_FAIL ($(head -1 "$R/logs/anchor.log" | cut -c1-300))"
        return 4
      fi
    fi
    # all anchors first (ANCHOR_POLICY=all) so that a bad workset never burns agent money on the others
    if [ "${ANCHOR_POLICY:-all}" = all ] && ! is_data_op "$OP"; then
      phase "WAIT all anchors (max ${ANCHOR_WAIT_MAX_S:-3600}s)"
      local tw=$SECONDS
      while :; do
        [ $((SECONDS - tw)) -lt "${ANCHOR_WAIT_MAX_S:-3600}" ] || { phase "ABORTED (anchor wait timeout; a role container died?)"; return 5; }
        local done_n=0 fail=""
        local group=0
        for o in $OPS; do
          is_data_op "$o" && continue
          group=$((group + 1))
          [ -f "$FR/runs/$o/ANCHOR_PASS" ] && done_n=$((done_n + 1))
          [ -f "$FR/runs/$o/ANCHOR_FAIL" ] && { done_n=$((done_n + 1)); fail="$fail $o"; }
        done
        [ -n "$fail" ] && { phase "ABORTED (anchor failed:$fail; ANCHOR_POLICY=all)"; return 5; }
        [ "$done_n" -eq "$group" ] && break
        sleep 15
      done
    fi
    local gate; gate=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["gate_db"])' "$R/ws/operators/$OP/scripts/gate.json")
    if [ ! -d "$R/engine/.git" ]; then
      phase "ENGINE checkout"
      bash "$K/node/prep_engine.sh" "$K/stage/engine_$OP" "$R/ws" "$R/engine" "$OP" \
        "$FR/skill/scripts/workset/prepare_forge_workspace.py" "$gate" >> "$R/logs/role.log" 2>&1 \
        || { phase "ENGINE_FAIL (logs/role.log)"; return 6; }
      if [ -n "${BEST_FROM:-}" ]; then
        apply_best "$OP" "$R/engine" >> "$R/logs/role.log" 2>&1 || { phase "BEST_FAIL (logs/role.log)"; return 6; }
      fi
    fi
    if [ -n "$PREV" ]; then
      phase "STAGGER wait for $PREV baseline_measured (max ${STAGGER_MAX_S:-1200}s; notes N10)"
      local t0=$SECONDS
      while [ $((SECONDS - t0)) -lt "${STAGGER_MAX_S:-1200}" ]; do
        grep -qs baseline_measured "$FR/runs/$PREV/engine/forge_experiments/events.jsonl" && break
        grep -qsE "FORGE_EXIT|ABORTED|_FAIL" "$FR/runs/$PREV/phase.txt" && break
        sleep 10
      done
    fi
    phase "FORGE fresh (gate $gate dB, ${MAX_HOURS}h, model $FORGE_MODEL, KB $AKLR_KB_ROOT)"
    sh "$R/engine/.infera_forge_workset/operators/$OP/run_forge.sh" --dry-run --workspace "$R/engine" --gpu "$GPU" \
      --max-hours "$MAX_HOURS" --model "$FORGE_MODEL" --snr-threshold "$gate" > "$R/logs/forge_cmd.txt" 2>&1
    cd "$R/engine" || return 7
    unset E2E_FORGE_IMPL
    sh "$R/engine/.infera_forge_workset/operators/$OP/run_forge.sh" --workspace "$R/engine" --gpu "$GPU" \
      --max-hours "$MAX_HOURS" --model "$FORGE_MODEL" --snr-threshold "$gate" >> "$R/logs/forge.log" 2>&1
  else
    phase "FORGE resume (${MAX_HOURS}h more, KB $AKLR_KB_ROOT)"
    cd "$R/engine" || return 7
    unset E2E_FORGE_IMPL
    sh "$R/engine/.infera_forge_workset/operators/$OP/run_forge.sh" --resume --workspace "$R/engine" --gpu "$GPU" \
      --max-hours "$MAX_HOURS" --model "$FORGE_MODEL" >> "$R/logs/forge.log" 2>&1
  fi
  local rc=$?
  phase "FORGE_EXIT rc=$rc ($mode)"
  return $rc
}

apply_best() {   # apply_best OP ENGINE: round-1 patches of OP (workset paths excluded) as one "start" commit on the baseline
  local OP=$1 E=$2 d=$BEST_FROM/patches/$1 n=0 v="BEST_UPTO_$1"
  local upto=${!v:-0}
  ls "$d"/*.patch >/dev/null 2>&1 || { echo "BEST_FROM: no patches in $d"; return 1; }
  for p in "$d"/*.patch; do
    n=$((n + 1)); [ "$upto" -gt 0 ] && [ "$n" -gt "$upto" ] && break
    git -C "$E" apply --index --exclude='.infera_forge_workset/*' --exclude='forge_experiments/*' "$p" \
      || { echo "BEST_FROM: $p does not apply"; return 1; }
  done
  git -C "$E" commit -q -m "round-${ROUND:-2} start: $OP round-$((${ROUND:-2} - 1)) best ($((upto > 0 ? upto : n)) patches from $BEST_FROM)"
  echo "BEST_FROM applied: $(git -C "$E" log --oneline -1)"
  phase "BEST_FROM applied ($(git -C "$E" rev-parse --short HEAD))"
}

protected_diff() {   # sealed ws vs the workset copy inside an exported engine commit (N17), ignoring the spec copy
  python3 - "$1" "$2" <<'PY'
import hashlib, pathlib, sys
a, b = map(pathlib.Path, sys.argv[1:])
def h(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and not str(p).endswith("scripts/invocation_spec.json")}
ha, hb = h(a), h(b)
bad = sorted(k for k in set(ha) | set(hb) if ha.get(k) != hb.get(k))
print("protected OK" if not bad else "PROTECTED-CHANGED " + " ".join(bad))
PY
}

remeasure() {
  mkdir -p "$FR/remeasure" "$NS/remeasure"
  while :; do
    hb remeasure "scan"
    for OP in $OPS; do
      local E=$FR/runs/$OP/engine WS=$FR/runs/$OP/ws
      [ -d "$E/.git" ] && [ -f "$WS/operators/$OP/scripts/gate.json" ] || continue
      local base; base=$(git -C "$E" rev-list --max-parents=0 HEAD 2>/dev/null | tail -1)
      for sha in $(git -C "$E" rev-list --reverse HEAD "^$base" 2>/dev/null); do
        local D=$FR/remeasure/$OP/$sha
        [ -e "$D/compare.json" ] || [ -e "$D/FAILED" ] && continue
        mkdir -p "$D/src"
        hb remeasure "$OP $sha"
        git -C "$E" archive "$sha" | tar -x -C "$D/src"
        local entry; entry=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["entry"])' "$D/src/EDITABLE_SOURCES.json")
        protected_diff "$WS" "$D/src/.infera_forge_workset" > "$D/protected.txt"
        git -C "$E" show --stat --format='%H %s' "$sha" > "$D/commit.txt" 2>&1
        if ! "$WS/run_correctness.sh" --impl "$D/src/$entry" --json "$D/cand_corr.json" > "$D/corr.log" 2>&1; then
          echo "correctness (see corr.log; $(grep -c 'allclose: .*=False' "$D/corr.log") failing cases)" > "$D/FAILED"
          continue
        fi
        "$WS/run_performance.sh" --json "$D/base1.json" > "$D/base1.log" 2>&1 \
          && "$WS/run_performance.sh" --impl "$D/src/$entry" --json "$D/cand.json" > "$D/cand.log" 2>&1 \
          && "$WS/run_performance.sh" --json "$D/base2.json" > "$D/base2.log" 2>&1 \
          || { echo "performance run failed (see *.log)" > "$D/FAILED"; continue; }
        python3 "$K/node/kfkit.py" compare "$D/base1.json" "$D/cand.json" "$D/base2.json" "$D/cand_corr.json" \
          "$D/compare.json" > "$D/compare.log" 2>&1
        cp "$D/compare.json" "$NS/remeasure/${OP}_${sha:0:10}.json"
        # round 2 (leader 15:08Z): the line's speedups are vs the ORIGINAL production incumbent (sealed ws baseline =
        # cumulative, comparable to round 1); the increment vs the round-2 start commit is appended as a second column
        local inc="" st; st=$(git -C "$E" log --format='%H %s' "^$base" HEAD | awk -v pat="round-${ROUND:-2} start:" 'index($0, pat){print $1}' | tail -1)
        if [ -n "$st" ] && [ -f "$FR/remeasure/$OP/$st/compare.json" ]; then
          inc=$(python3 -c 'import json,sys
c=json.load(open(sys.argv[1]))["bins"]; s=json.load(open(sys.argv[2]))["bins"]; k="weighted_speedup"
print(" ".join(b + ": %.4fx" % (c[b][k] / s[b][k]) for b in c if b in s))' \
            "$D/compare.json" "$FR/remeasure/$OP/$st/compare.json" 2>/dev/null)
          inc=" || vs r${ROUND:-2}-start ${st:0:7}: ${inc}"
        fi
        echo "$(ts) $OP ${sha:0:10} $(cat "$D/protected.txt") | $(tail -1 "$D/compare.log")${inc}" >> "$NS/remeasure/REMEASURE.log"
      done
    done
    hb remeasure "idle"
    sleep 600
  done
}

monitor() {
  while :; do
    hb monitor "tick"
    { date -u +%FT%TZ; rocm-smi --showuse --showmemuse --showpower 2>/dev/null | grep -E "^(GPU|[0-9])" | head -40; } \
      > "$FR/state/rocm_smi.txt" 2>&1
    python3 "$K/node/kfkit.py" status "$FR" "$NS" > "$FR/state/status.log" 2>&1
    sleep 300
  done
}

case "$ROLE" in
  campaign) shift; campaign "$@" ;;
  remeasure) remeasure ;;
  monitor) monitor ;;
  *) echo "unknown role $ROLE" >&2; exit 2 ;;
esac
