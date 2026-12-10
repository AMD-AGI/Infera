#!/usr/bin/env bash
# gap_pass.sh <job> <runid> [steps="prep calib_build calib_smoke arms overlay table"]
#   (node side, via launch.sh <job> gap_pass.sh <job> <rid>; add "p256" to the steps for the optional arm 4)
# Gap kit (kit_force_v3, 2026-12-09; DESIGN.md): part-20 arms on/forces/overlay at c320 on the AKLR 0.5.23 image, each with
# ONE calibrated-profiler window (40 VERIFY forwards per D rank, CALIB=1) during the scored phase, then the per-kernel
# attribution table (calib/analysis/gap_attrib.py) of the bin 21-40 D-step gap. One node, in this order:
#   prep         clone merge 648f7597 (= aln13/afs13 checkout) from the force bundle; measured_rid6 + measured_merged (sha256)
#   calib_build  fork rocprofiler-sdk json-tool built in the AKLR image (CPU, calib/node/calib_build.sh -> $CAL_LCP)
#   calib_smoke  1-GPU torch-graph probe with the D mounts (GPU $SMOKE_GPU, default 7); must PASS before any arm
#   arms         on (gn<rid>) = aln13; forces (gs<rid>) = afs13 (ONLY the measured dir differs)
#   overlay      (gk<rid>) = alk14 with OVL=overlay6_0523_idx2 after its gate; if the gate fails or the arm dies at
#                startup, once more as overlayb (gb<rid>) with OVL_FALLBACK=overlay6_0523_idx (alk14's dir)
#   p256         (gp<rid>, optional) = forces with P256_SRC (checkout with the page-256 smla schema) + P256_MDIR
#   table        $RES/pd/all.r<rid>.gap.md: AgentX table, D step bins + accept, pass criteria (AKLR arms), and
#                $RES/pd/gap.r<rid>.md: gap_attrib.py on the arms' calib windows (traces node-local). Steps "table" alone
#                re-runs it for an earlier pass (no preflight); GAP_RULES=<node path of a [regex, family] json> adds rules.
# Markers (the waiter keys on them): GAP_PASS_DONE / GAP_PASS_PARTIAL / GAP_PASS_FAIL <why>. DONE and PARTIAL carry
# windows=[<arm>:<closed>/<planned> ...] and gap_attrib_rc=<rc>; PARTIAL = some planned arm has no closed window or
# gap_attrib rc != 0. Heartbeat every 10 min while waiting.
# v3b (2026-12-09 review fixes):
#   - calib_build runs right after the image is present, BEFORE the wait for other kit passes (CPU only, no GPU, no
#     other container touched); skipped when calib_build_only.sh already left a verified build (flock-serialized).
#   - idle guard: burn_node.sh on GPUs 6,7 ONLY from "node free" until the arms, and between the on/forces arms and the
#     overlay arm (gates); stopped by PID (burn_node.sh stop) before any run_ab and on exit. BURN=0 disables.
#   - windows: GAP_WINDOWS=<N>x<S> (default 3x40). If the smoke's multiwin probe (3 windows, paused between) does not
#     PASS, the pass falls back to 1x120. Passed to D as CALIB_NWIN/CALIB_NSTEPS (chain_env.sh -> /tmp/calib/WINDOWS).
#   - calib_smoke default GPU 0 (6,7 carry the burn).
# Writes only under $LOC (node-local) and $FNFS/results/$HOST (sync_results); run dirs on the chain's NFS runs dir with NEW
# tags only (preflight refuses used tags). Never deletes.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
JOB=${1:?job}; RID=${2:?runid}; STEPS=${3:-prep calib_build calib_smoke arms overlay table}
mkdir -p "$RES/pd"; LOGF=$RES/gap_pass_r$RID.log; exec > >(tee -a "$LOGF") 2>&1
echo $$ > "$RES/gap_pass_r$RID.pid"
ARMS_STARTED=0
fail() { [ "$ARMS_STARTED" = 1 ] && table; burn stop; say "GAP_PASS_FAIL $*"; sync_results; exit 1; }
burn() {  # idle guard on GPUs 6,7 only (burn_node.sh); "stop" must succeed before engines start
  if [ "$1" = start ]; then bash "$K/burn_node.sh" start "${BURN_S:-3600}"; return 0; fi
  bash "$K/burn_node.sh" stop
}
trap 'bash "$K/burn_node.sh" stop > /dev/null 2>&1' EXIT
say "gap_pass start host=$HOST job=$JOB rid=$RID steps=[$STEPS] kit=$K"

BUN=aklr_force_20261208.bundle
ON_REF=local/dsv41-all-20261205-045150; ON_SHA=648f7597aacf9d247d7300a2e364d95a12c4a883
MAIN_SHA=13fecdce7427a2cd26798c05ff2fc6ca1bdc2c95
OVL=${GAP_DRY_OVL:-/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx2}   # race fix (forge2), never GPU-run before
OVL_FB=${OVL_FALLBACK:-${GAP_DRY_OVL_FB:-/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx}}   # alk14 passed with it
RUNS=${FORCE_DRY_RUNS:-/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs}
W=$LOC/gap_20261209/r$RID            # node-local: measured dirs of this pass
SRC_ON=$LOC/src/gap_r$RID.on
td() { echo "s16-$1$RID-2p1d4-stickyp2-mr1024-m085d084"; }
CT() { echo "$SGL_LOCAL_ROOT/$(td "$1")/d0/tmp/calib"; }   # calib trace dir of arm tag prefix $1 (node-local)

# preflight: every tag/dir this pass would create must be new (steps "table" alone = re-run the summary of an earlier pass)
[ "$(echo $STEPS)" = table ] || for t in gn gs gk gb gp; do [ -e "$RUNS/$(td $t)" ] && fail "REFUSE run tag $t$RID already used on NFS; pick another rid"; done
[ "$(echo $STEPS)" = table ] || for d in "$W" "$SRC_ON" "$LOC/overlay/gate_gap_r$RID" "$LOC/overlay/gate_gapb_r$RID"; do [ -e "$d" ] && fail "REFUSE $d exists; pick another rid"; done
[ -f "$FNFS/src/$BUN" ] || fail "no bundle $FNFS/src/$BUN"
if [[ " $STEPS " == *" p256 "* ]]; then
  [ -d "${P256_SRC:-/nonexistent}/.git" ] && [ -d "${P256_MDIR:-/nonexistent}" ] || fail "step p256 needs P256_SRC (checkout) and P256_MDIR (measured dir)"
fi

hb() { n=$((n + 1)); [ $((n % 30)) = 0 ] && say "heartbeat: waiting for $1"; sleep 20; }   # one line per 10 min
n=0; until docker image inspect "$IMG" > /dev/null 2>&1; do hb image; done; say "image present"
if [[ " $STEPS " == *" calib_build "* ]]; then
  bash "$K/calib/node/calib_build.sh" "$CAL_LCP" || fail "calib build (see $CAL_LCP/logs/build.log)"
  mkdir -p "$RES/calib"; cp "$CAL_LCP/image_facts.env" "$CAL_LCP/build/BUILD_OK" "$RES/calib/" 2> /dev/null
  cp "$CAL_LCP/logs/build.log" "$RES/calib/build.log" 2> /dev/null
fi

n=0; while pgrep -f "combined.sh|after_alk|gate_only.sh|validate_op.sh|force_pass.sh" > /dev/null; do hb "other kit pass"; done
n=0; while docker ps --format '{{.Names}}' | grep -qE '^yihou-dsv41-(s16-|idxsmk-|aklr-val-)'; do hb "other kit containers"; done
say "node free of other kit passes"
[ "$(echo $STEPS)" = table ] || burn start

if [[ " $STEPS " == *" prep "* ]]; then
  mkdir -p "$W" "$LOC/src"; cp -n "$FNFS/src/$BUN" "$LOC/src/$BUN" || fail "bundle copy"
  docker run --rm --name "yihou-dsv41-aklr-clone-on-g$RID" ${JOB:+--label spur_job_id=$JOB} -v "$LOC:/w" --entrypoint bash "$IMG" -ec "
    git clone -q --branch $ON_REF /w/src/$BUN /w/src/$(basename "$SRC_ON")
    cd /w/src/$(basename "$SRC_ON"); git config --global --add safe.directory '*'
    echo head \$(git rev-parse HEAD) origin/main \$(git rev-parse origin/main)" > "$W/clone_on.txt" 2>&1 || fail "clone $ON_REF: $(tail -3 "$W/clone_on.txt")"
  grep -q "^head $ON_SHA origin/main $MAIN_SHA\$" "$W/clone_on.txt" || fail "clone on heads: $(cat "$W/clone_on.txt"), want $ON_SHA / $MAIN_SHA"
  say "checkout on: $(cat "$W/clone_on.txt")"
  for m in measured_rid6 measured_merged; do
    cp -a "$FNFS/$m" "$W/$m" || fail "copy $m"
    (cd "$W/$m" && sha256sum -c --quiet "$FNFS/$m.sha256") || fail "sha256 of $m differs from $FNFS/$m.sha256"
  done
  say "measured dirs node-local in $W (sha256 ok)"
fi

n=0; until [ -f "$MODEL/.complete" ]; do hb weights; done; say "weights staged"

if [[ " $STEPS " == *" calib_smoke "* ]]; then
  bash "$K/calib/node/calib_smoke.sh" "$CAL_LCP" "${SMOKE_GPU:-7}" || fail "calib smoke did not PASS (see $CAL_LCP/out/smoke-*/smoke.log); fallback = DESIGN 1.3 torch profiler, not in this kit"
  d=$(ls -dt "$CAL_LCP"/out/smoke-* | head -1); mkdir -p "$RES/calib/$(basename "$d")"
  cp "$d"/*.log "$d"/validate-*.json "$RES/calib/$(basename "$d")/" 2> /dev/null; say "calib smoke PASS ($d)"
  GW=${GAP_WINDOWS:-3x40}
  if [ "${GW%x*}" -gt 1 ] && ! grep -q '^multiwin PASS' "$d/smoke.log"; then
    say "multiwin smoke did not PASS ($(grep -m1 '^multiwin' "$d/smoke.log")); windows 1x120 instead of $GW"; GW=1x120; fi
fi
GW=${GW:-${GAP_WINDOWS:-3x40}}; export CALIB_NWIN=${GW%x*} CALIB_NSTEPS=${GW#*x}
say "profile windows per arm: $CALIB_NWIN x $CALIB_NSTEPS VERIFY forwards"

GA_RC=na; WSTAT=""
wstat() {  # wstat <tag prefix>: "<closed>/<planned>" from the run dir's calib/window_wall.txt (v2 files: ranks_closed=4 -> 1/1)
  local f; f=$RUNS/$(td "$1")/calib/window_wall.txt; [ -f "$f" ] || f=$(CT "$1")/window_wall.txt
  [ -f "$f" ] || { echo 0/0; return; }
  local c p; c=$(grep -m1 '^windows_closed=' "$f" | cut -d= -f2); p=$(grep -m1 '^windows_planned=' "$f" | cut -d= -f2)
  if [ -z "$c" ]; then [ "$(grep -m1 '^ranks_closed=' "$f" | cut -d= -f2)" -ge 4 ] 2>/dev/null && c=1 || c=0; p=1; fi
  ls "$(CT "$1")"/trace-*.json > /dev/null 2>&1 || c=0   # no trace on the node = no usable window
  echo "$c/${p:-?}"
}
table() {  # summary of whatever arms have a bench result + the attribution table over the arms with a calib window
  local a=() dirs=() crit=() ga=() x t
  for x in gn:on gs:forces gp:p256 gk:overlay gb:overlayb; do   # overlay last: gap_attrib pairs first:last = on:overlay
    t=$(td "${x%%:*}")
    [ -f "$RUNS/$t-c320/bench/inferencex_result.json" ] || continue
    a+=("${x##*:}=/n/$t-c320/bench/inferencex_result.json"); dirs+=("/n/$t")
    case ${x##*:} in on|forces|p256) crit+=("${x##*:}=/n/$t") ;; esac
    [ -f "$(CT "${x%%:*}")/window_wall.txt" ] && ls "$(CT "${x%%:*}")"/trace-*.json > /dev/null 2>&1 && ga+=("${x##*:}:${x%%:*}")
  done
  { echo "# gap pass r$RID on $HOST, c320: on (gn$RID) / forces (gs$RID) / overlay (gk$RID; gb$RID = fallback overlay dir) / p256 (gp$RID)"
    for x in gn gs gk gb gp; do head -1 "$RUNS/$(td $x)/aklr_arm.txt" 2>/dev/null; grep -h '^calib=' "$RUNS/$(td $x)/aklr_arm.txt" 2>/dev/null; done; echo
    if [ ${#a[@]} -gt 0 ]; then
      docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$RUNS:/n:ro" -v "$K/pd:/k:ro" --entrypoint python3 "$IMG" /k/compare.py "${a[@]}"; echo
      echo "## D decode step by #running-req bin (all lines incl. the ~1.5 s profile window; gap.r$RID.md has the window-excluded KPI)"
      docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$RUNS:/n:ro" -v "$K/pd:/k:ro" --entrypoint python3 "$IMG" /k/decode_steps_b20.py "${dirs[@]}"; echo
    else echo "no arm has a bench result yet"; fi
    [ ${#crit[@]} -gt 0 ] && docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$RUNS:/n:ro" -v "$K/pd:/k:ro" --entrypoint python3 "$IMG" /k/pass_criteria.py "${crit[@]}"
    for x in gn gs gk gb gp; do [ -f "$RUNS/$(td $x)/calib/FINALIZE.txt" ] && echo "calib $x$RID: $(cat "$RUNS/$(td $x)/calib/FINALIZE.txt"); $(grep -h '^band=\|^ranks_closed=' "$RUNS/$(td $x)/calib/window_wall.txt" 2>/dev/null | tr '\n' ' ')"; done
  } > "$RES/pd/all.r$RID.gap.md" 2>&1
  if [ ${#ga[@]} -ge 2 ]; then   # attribution: one throwaway container, traces read-only from the node-local D /tmp dirs
    local mv=() args=() y nm tp
    local ov="" have=" "
    for y in "${ga[@]}"; do nm=${y%%:*}; tp=${y##*:}; mv+=(-v "$(CT "$tp"):/c/$nm:ro"); args+=(--arm "$nm=/c/$nm" --run "$nm=/n/$(td "$tp")")
      have="$have$nm "; case $nm in overlay|overlayb) ov=$nm ;; esac; done
    local pr=""   # explicit pairs: the reference gap on:overlay first, then the steps on->forces->overlay (+ p256)
    for y in "on:$ov" on:forces "forces:$ov" forces:p256 "p256:$ov"; do
      [[ "$have" == *" ${y%%:*} "* ]] && [[ "$have" == *" ${y##*:} "* ]] && [ -n "${y##*:}" ] && pr="$pr${pr:+,}$y"; done
    [ -n "$pr" ] && args+=(--pairs "$pr")
    if [ -n "${GAP_RULES:-}" ]; then cp "$GAP_RULES" "$RES/pd/rules_extra.r$RID.json" && args+=(--rules-extra "/o/rules_extra.r$RID.json"); fi   # extra [regex, family] rules
    docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$RUNS:/n:ro" -v "$K/calib/analysis:/a:ro" -v "$RES/pd:/o" "${mv[@]}" --entrypoint python3 "$IMG" \
      -I /a/gap_attrib.py "${args[@]}" --bs 21-40 --out "/o/gap.r$RID" > "$RES/pd/gap.r$RID.log" 2>&1
    local rc=$?; GA_RC=$rc; echo "gap_attrib rc=$rc (arms ${ga[*]}) -> $RES/pd/gap.r$RID.md" >> "$RES/pd/all.r$RID.gap.md"
    [ "$rc" = 3 ] && echo "gap_attrib BLOCKED: unmapped kernels above 1% each or 'other' above 2% of the step; extend rules (--rules-extra) and rerun table" >> "$RES/pd/all.r$RID.gap.md"
  else GA_RC=none; echo "gap_attrib not run: fewer than 2 arms with a finalized calib window (${ga[*]:-none})" >> "$RES/pd/all.r$RID.gap.md"; fi
  # window status of the planned arms: on, forces, the overlay arm that ran (gk, else gb), p256 if requested
  local ovt=gk; [ -e "$RUNS/$(td gb)" ] && ovt=gb
  WSTAT="on:$(wstat gn) forces:$(wstat gs) $([ $ovt = gb ] && echo overlayb || echo overlay):$(wstat $ovt)"
  [[ " $STEPS " == *" p256 "* ]] && WSTAT="$WSTAT p256:$(wstat gp)"
  echo "windows=[$WSTAT] gap_attrib_rc=$GA_RC" >> "$RES/pd/all.r$RID.gap.md"
  cat "$RES/pd/all.r$RID.gap.md"; [ -f "$RES/pd/gap.r$RID.md" ] && sed -n '/## Gap lines/,/## Phase/p' "$RES/pd/gap.r$RID.md"
}

if [[ " $STEPS " == *" arms "* ]]; then
  ARMS_STARTED=1; burn stop || fail "burn on GPUs 6,7 did not stop; no engine start"
  CALIB=1 CALIB_LCP=$CAL_LCP SRC_on=$SRC_ON AKLR_MDIR_on=$W/measured_rid6 SRC_forces=$SRC_ON AKLR_MDIR_forces=$W/measured_merged \
    bash "$K/pd/run_ab.sh" "$JOB" all 320 "$RID" "on forces" || fail "arm on/forces (run_ab rc=$?), see $RES/pd/go_{gn,gs}$RID.log"
  say "arms on, forces done -> $RES/pd/all.r$RID.on-forces.md"; burn start
fi

gate() {  # gate <ovl dir> <gate dir>: forge2's smoke on a fresh node-local copy (GPU 0)
  local G=$2 O=$RES/$(basename "$2"); mkdir -p "$O" "$LOC/overlay"; cp -a "$1" "$G" || return 9
  say "overlay gate on fresh copy $G of $1"
  OVL=$G IMG=$IMG GPU=0 OUT=$O bash "$G/smoke_idx_0523_run.sh" > "$O/gate_driver.log" 2>&1; local rc=$?
  say "gate rc=$rc last: $(tail -1 "$O/gate_driver.log")"
  [ "$rc" = 0 ] && tail -1 "$O/gate_driver.log" | grep -q GATE_PASS
}
OVL_OK=0
if [[ " $STEPS " == *" overlay "* ]]; then
  ARMS_STARTED=1; use=overlay; dir=$OVL
  if [ "${GATE:-1}" != 0 ] && ! gate "$OVL" "$LOC/overlay/gate_gap_r$RID"; then say "gate of $OVL failed; fallback $OVL_FB"; use=overlayb; dir=$OVL_FB; fi
  if [ "$use" = overlayb ] && [ "${GATE:-1}" != 0 ]; then gate "$OVL_FB" "$LOC/overlay/gate_gapb_r$RID" || fail "overlay gates failed for $OVL and $OVL_FB"; fi
  burn stop || fail "burn on GPUs 6,7 did not stop; no engine start"
  CALIB=1 CALIB_LCP=$CAL_LCP OVL_DIR=$dir bash "$K/pd/run_ab.sh" "$JOB" all 320 "$RID" "$use"; rc=$?
  if [ "$rc" != 0 ] && [ "$use" = overlay ] && grep -q "died during startup" "$RUNS/$(td gk)/s3.log" 2>/dev/null; then
    say "arm overlay ($OVL) died at startup; rerun as overlayb with $OVL_FB"
    { [ "${GATE:-1}" = 0 ] || gate "$OVL_FB" "$LOC/overlay/gate_gapb_r$RID"; } || fail "fallback overlay gate failed"
    burn stop || fail "burn on GPUs 6,7 did not stop; no engine start"
    CALIB=1 CALIB_LCP=$CAL_LCP OVL_DIR=$OVL_FB bash "$K/pd/run_ab.sh" "$JOB" all 320 "$RID" overlayb; rc=$?
  fi
  [ "$rc" = 0 ] || fail "arm overlay (run_ab rc=$rc), see $RES/pd/go_g{k,b}$RID.log"
  OVL_OK=1; say "arm overlay done"
fi

if [[ " $STEPS " == *" p256 "* ]]; then
  burn stop || fail "burn on GPUs 6,7 did not stop; no engine start"
  CALIB=1 CALIB_LCP=$CAL_LCP SRC_p256=$P256_SRC AKLR_MDIR_p256=$P256_MDIR bash "$K/pd/run_ab.sh" "$JOB" all 320 "$RID" p256 \
    || fail "arm p256 (run_ab rc=$?), see $RES/pd/go_gp$RID.log"
  say "arm p256 done"
fi

[[ " $STEPS " == *" table "* ]] && table
burn stop
if [[ " $STEPS " == *" table "* ]]; then
  mk=GAP_PASS_DONE; [ "$GA_RC" = 0 ] || mk=GAP_PASS_PARTIAL
  for w in $WSTAT; do x=${w#*:}; [ "${x%/*}" -ge 1 ] 2>/dev/null || mk=GAP_PASS_PARTIAL; done
else mk=GAP_PASS_DONE; WSTAT="(no table step)"; fi
sync_results; say "$mk rid=$RID overlay_ran=$OVL_OK windows=[$WSTAT] gap_attrib_rc=$GA_RC"
