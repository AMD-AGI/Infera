#!/usr/bin/env bash
# gap_pass.sh <job> <runid> [steps="prep calib_build calib_smoke arms overlay table"]
#   (node side, via launch.sh <job> gap_pass.sh <job> <rid>)
# Gap kit v3b (kit_force_v3b, 2026-12-09/10; RUNPLAN.md): D-only arms at c320 on the AKLR 0.5.23 image, each arm run with
# K calibrated-profiler windows on D (CALIB=1), the SGLang expert distribution recorder around every window (MOE_REC=1),
# a post-bench text sample, and the overlay's kfov hit files (already in <run>/d0/kfov on NFS); then the per-kernel
# attribution (calib/analysis/gap_attrib.py) of the bin 21-40 D step, MoE load (moe_load.py) and overlay hits (kfov_hits.py).
#   calib_build  right after the image is present, before waiting for other kit passes (CPU only); skipped if a verified
#                build exists (calib_build_only.sh / an earlier pass on this node)
#   [wait until no other kit pass/container runs]  then the idle guard: burn_node.sh on GPUs 6,7 ONLY
#   prep         clone merge 648f7597 (= aln13/afs13 checkout) from the force bundle; measured_rid6 + measured_merged (sha256)
#   calib_smoke  1-GPU probes with the D mounts (GPU $SMOKE_GPU, default 0): mode window must PASS; mode multiwin decides
#                the windows: GAP_WINDOWS (default 3x40 = 3 windows of 40 VERIFY forwards per D rank), 1x120 if multiwin fails
#   recorder     CPU check that the image's SGLang has the expert distribution recorder; else MOE_REC=0 (logged)
#   gates        forge2's smoke (GPU 0) of every overlay arm's dir; a failed gate drops that arm
#   [burn stopped by PID before any engine]
#   rounds       ROUNDS (default 2) x GAP_ARMS (default "on ovl2 ovl4 ovl3"; even rounds reversed), one run_ab call per arm,
#                back to back. on = aln13 (gn); ovl2/ovl3/ovl4 = Forge overlay6_0523_idx2/idx3/idx4 (k2/k3/k4), no AKLR;
#                also available: forces (gs), overlay (gk, OVL), overlayb (gb, OVL_FALLBACK), p256 (gp). Round r>1 tags end in b, c.
#   table        $RES/pd/all.r<rid>.gap.md (AgentX table, D step bins + accept, pass criteria, calib lines),
#                gap.r<rid>.md/.json (gap_attrib over all arm runs), moe.r<rid>.md/.json, kfov.r<rid>.md/.json.
#                "table" alone re-runs it while the traces are node-local (no preflight); GAP_RULES adds [regex, family] rules.
# Markers (the waiter keys on them): GAP_PASS_DONE / GAP_PASS_PARTIAL / GAP_PASS_FAIL <why>. DONE and PARTIAL carry
# rounds=, arms=, windows=[<arm>:<closed>/<planned> per round], failed=, dropped=, gap_attrib_rc=; PARTIAL = an arm run
# failed or has no closed window, a gate dropped an arm, or gap_attrib rc != 0. Heartbeat every 10 min while waiting.
# burn_node.sh stop also runs on exit. The node is released by the waiter (wait_gap.sh ON_END), not by this script.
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

n=0; while pgrep -f "combined.sh|after_alk|gate_only.sh|validate_op.sh|force_pass.sh|p0_run.sh" > /dev/null; do hb "other kit pass"; done
n=0; while docker ps --format '{{.Names}}' | grep -qE '^yihou-dsv41-(s16-|idxsmk-|aklr-val-|aklr-p0-)'; do hb "other kit containers"; done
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
  bash "$K/calib/node/calib_smoke.sh" "$CAL_LCP" "${SMOKE_GPU:-0}" || fail "calib smoke did not PASS (see $CAL_LCP/out/smoke-*/smoke.log); fallback = DESIGN 1.3 torch profiler, not in this kit"
  d=$(ls -dt "$CAL_LCP"/out/smoke-* | head -1); mkdir -p "$RES/calib/$(basename "$d")"
  cp "$d"/*.log "$d"/validate-*.json "$RES/calib/$(basename "$d")/" 2> /dev/null; say "calib smoke PASS ($d)"
  GW=${GAP_WINDOWS:-3x40}
  if [ "${GW%x*}" -gt 1 ] && ! grep -q '^multiwin PASS' "$d/smoke.log"; then
    say "multiwin smoke did not PASS ($(grep -m1 '^multiwin' "$d/smoke.log")); windows 1x120 instead of $GW"; GW=1x120; fi
fi
GW=${GW:-${GAP_WINDOWS:-3x40}}; export CALIB_NWIN=${GW%x*} CALIB_NSTEPS=${GW#*x}
say "profile windows per arm: $CALIB_NWIN x $CALIB_NSTEPS VERIFY forwards"

# ---- arms, rounds, table (v3b, 12-10) -----------------------------------------------------------------------------------
# GAP_ARMS (default "on ovl2 ovl4 ovl3"): on / forces / p256 = AKLR arms (prep checkout + measured dirs); overlay (OVL),
# overlayb (OVL_FALLBACK) and ovl2 / ovl3 / ovl4 (OVL_DIR_ovl<N>, default the NFS overlay6_0523_idx<N> dirs) = Forge overlay
# arms (no AKLR), each gated (GPU 0) before round 1; an arm whose gate fails is dropped (-> PARTIAL).
# ROUNDS (default 2) x GAP_ARMS in the same order every round (ABCD ABCD; ORDER=mirror: even rounds reversed); round r
# uses rid <rid>, <rid>b, <rid>c ... GAP_SEQ="a b c a" overrides both: an explicit run sequence; the k-th run of an arm is
# its round k. onfix = AKLR-on with a fixed-smla checkout (ONFIX_SRC, a git checkout on the node) + ONFIX_MDIR (measured
# dir serving rows 180/192/240); neither is built by this kit.
# Every arm is its own run_ab call, back to back (the next arm's engines start when the previous arm's stop: no idle gap);
# a failed arm run is recorded and the pass goes on (-> PARTIAL).
ROUNDS=${ROUNDS:-2}; GAP_ARMS=${GAP_ARMS:-on ovl2 ovl4 ovl3}; ORDER=${ORDER:-repeat}
NO=/shared_nfs/yihou/aklr_node_20261204
: "${OVL_DIR_ovl2:=${GAP_DRY_OVL2:-$NO/overlay6_0523_idx2}}" "${OVL_DIR_ovl3:=${GAP_DRY_OVL3:-$NO/overlay6_0523_idx3}}" "${OVL_DIR_ovl4:=${GAP_DRY_OVL4:-$NO/overlay6_0523_idx4}}"
OVL_DIR_overlay=$OVL; OVL_DIR_overlayb=$OVL_FB
export MOE_REC=${MOE_REC:-1} TEXT_SAMPLE=${TEXT_SAMPLE:-1}
rs() { [ "$1" = 1 ] && echo "" || echo "$(printf "\\x$(printf %x $((96 + $1)))")"; }   # round suffix: 1 -> "", 2 -> b, 3 -> c
pfx() { case $1 in on) echo gn ;; forces) echo gs ;; overlay) echo gk ;; overlayb) echo gb ;; p256) echo gp ;; onfix) echo gm ;; ovl2) echo k2 ;; ovl3) echo k3 ;; ovl4) echo k4 ;; *) echo "" ;; esac; }
isovl() { case $1 in overlay|overlayb|ovl2|ovl3|ovl4) return 0 ;; *) return 1 ;; esac; }
ovdir() { local v=OVL_DIR_$1; echo "${!v:-}"; }
tdr() { echo "s16-$(pfx "$1")$RID$(rs "$2")-2p1d4-stickyp2-mr1024-m085d084"; }   # tdr <arm> <round>
CTR() { echo "$SGL_LOCAL_ROOT/$(tdr "$1" "$2")/d0/tmp/calib"; }
rounds_of() { local o=() a; read -ra o <<< "$GAP_ARMS"; if [ "$ORDER" = mirror ] && [ $(( $1 % 2 )) = 0 ]; then for ((i=${#o[@]}-1;i>=0;i--)); do printf '%s ' "${o[$i]}"; done; else echo "${o[*]}"; fi; }
plan() {  # plan <arms>: "arm:round" pairs in run order (GAP_SEQ, else ROUNDS x arms)
  local out="" r a c; declare -A n=()
  if [ -n "${GAP_SEQ:-}" ]; then for a in $GAP_SEQ; do [[ " $1 " == *" $a "* ]] || continue; c=$(( ${n[$a]:-0} + 1 )); n[$a]=$c; out="$out $a:$c"; done
  else for r in $(seq 1 "$ROUNDS"); do for a in $(GAP_ARMS="$1" rounds_of "$r"); do out="$out $a:$r"; done; done; fi
  echo $out
}
if [ -n "${GAP_SEQ:-}" ]; then   # GAP_ARMS = distinct arms of the sequence; ROUNDS = most runs of one arm
  GAP_ARMS=$(echo $(tr ' ' '\n' <<< "$GAP_SEQ" | awk 'NF && !s[$0]++')); ROUNDS=$(tr ' ' '\n' <<< "$GAP_SEQ" | awk 'NF {c[$0]++} END {m=0; for (k in c) if (c[k] > m) m = c[k]; print m}')
fi
if [[ " $GAP_ARMS " == *" onfix "* ]]; then
  [ -d "${ONFIX_SRC:-/nonexistent}/.git" ] && [ -d "${ONFIX_MDIR:-/nonexistent}" ] || fail "arm onfix needs ONFIX_SRC (git checkout with the fixed smla, on the node) and ONFIX_MDIR (measured dir)"
fi
for a in $GAP_ARMS; do [ -n "$(pfx "$a")" ] || fail "unknown arm $a in GAP_ARMS"; isovl "$a" && { [ -f "$(ovdir "$a")/mounts.txt" ] || fail "arm $a: no overlay dir $(ovdir "$a")"; }; done
[ "$(echo $STEPS)" = table ] || for p_ in $(plan "$GAP_ARMS"); do a=${p_%:*}; r=${p_#*:}
  [ -e "$RUNS/$(tdr "$a" "$r")" ] && fail "REFUSE run tag $(pfx "$a")$RID$(rs "$r") already used on NFS; pick another rid"
  [ -e "$LOC/overlay/gate_${a}_r$RID" ] && fail "REFUSE $LOC/overlay/gate_${a}_r$RID exists; pick another rid"; done
GA_RC=na; WSTAT=""; FAILED=""; DROPPED=""
wstat() {  # wstat <arm> <round>: "<closed>/<planned>" from the run dir's calib/window_wall.txt (v2 file: ranks_closed=4 -> 1/1)
  local f c p; f=$RUNS/$(tdr "$1" "$2")/calib/window_wall.txt; [ -f "$f" ] || f=$(CTR "$1" "$2")/window_wall.txt
  [ -f "$f" ] || { echo 0/0; return; }
  c=$(grep -m1 '^windows_closed=' "$f" | cut -d= -f2); p=$(grep -m1 '^windows_planned=' "$f" | cut -d= -f2)
  if [ -z "$c" ]; then [ "$(grep -m1 '^ranks_closed=' "$f" | cut -d= -f2)" -ge 4 ] 2>/dev/null && c=1 || c=0; p=1; fi
  ls "$(CTR "$1" "$2")"/trace-*.json > /dev/null 2>&1 || c=0   # no trace on the node = no usable window
  echo "$c/${p:-?}"
}
table() {  # summary of the arm runs with a bench result + attribution, MoE load, overlay hits over all arm runs
  local a=() dirs=() crit=() t r nm sfx mv=() args=() margs=() kargs=() have=" "
  declare -A CD=() RD=() AD=()
  for r in $(seq 1 "$ROUNDS"); do for nm in $GAP_ARMS; do
    t=$(tdr "$nm" "$r"); sfx=$([ "$r" = 1 ] || echo ".r$r")
    [ -d "$RUNS/$t" ] && AD[$nm]="${AD[$nm]:+${AD[$nm]},}/n/$t"
    [ -f "$RUNS/$t-c320/bench/inferencex_result.json" ] || continue
    a+=("$nm$sfx=/n/$t-c320/bench/inferencex_result.json"); dirs+=("/n/$t")
    case $nm in on|forces|p256|onfix) crit+=("$nm$sfx=/n/$t") ;; esac
    if [ -f "$(CTR "$nm" "$r")/window_wall.txt" ] && ls "$(CTR "$nm" "$r")"/trace-*.json > /dev/null 2>&1; then
      mv+=(-v "$(CTR "$nm" "$r"):/c/${nm}_$r:ro"); CD[$nm]="${CD[$nm]:+${CD[$nm]},}/c/${nm}_$r"; RD[$nm]="${RD[$nm]:+${RD[$nm]},}/n/$t"
    fi
  done; done
  { echo "# gap pass r$RID on $HOST, c320, arms [$GAP_ARMS], $ROUNDS round(s) (even rounds reversed; tags of round r>1 end in b, c)"
    for r in $(seq 1 "$ROUNDS"); do for nm in $GAP_ARMS; do head -1 "$RUNS/$(tdr "$nm" "$r")/aklr_arm.txt" 2>/dev/null; grep -h '^calib=\|^moe_rec=' "$RUNS/$(tdr "$nm" "$r")/aklr_arm.txt" 2>/dev/null; done; done; echo
    if [ ${#a[@]} -gt 0 ]; then
      docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$RUNS:/n:ro" -v "$K/pd:/k:ro" --entrypoint python3 "$IMG" /k/compare.py "${a[@]}"; echo
      echo "## D decode step by #running-req bin (all lines incl. the profile windows; gap.r$RID.md has the window-excluded KPI)"
      docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$RUNS:/n:ro" -v "$K/pd:/k:ro" --entrypoint python3 "$IMG" /k/decode_steps_b20.py "${dirs[@]}"; echo
    else echo "no arm has a bench result yet"; fi
    [ ${#crit[@]} -gt 0 ] && docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$RUNS:/n:ro" -v "$K/pd:/k:ro" --entrypoint python3 "$IMG" /k/pass_criteria.py "${crit[@]}"
    for r in $(seq 1 "$ROUNDS"); do for nm in $GAP_ARMS; do f=$RUNS/$(tdr "$nm" "$r")/calib; [ -f "$f/FINALIZE.txt" ] && echo "calib $nm r$r: $(cat "$f/FINALIZE.txt"); $(grep -h '^band\|^ranks_closed\|^windows_\|^moe_rec' "$f/window_wall.txt" 2>/dev/null | tr '\n' ' ')"; done; done
  } > "$RES/pd/all.r$RID.gap.md" 2>&1
  for nm in $GAP_ARMS; do
    [ -n "${CD[$nm]:-}" ] && { have="$have$nm "; args+=(--arm "$nm=${CD[$nm]}" --run "$nm=${RD[$nm]}"); }
    [ -n "${AD[$nm]:-}" ] && { margs+=(--arm "$nm=${AD[$nm]}"); kargs+=(--arm "$nm=${AD[$nm]}"); }
  done
  if [ "$(wc -w <<< "$have")" -ge 2 ]; then
    local pr="" o=() i; read -ra o <<< "$have"
    if [ -n "${GAP_PAIRS:-}" ]; then pr=$GAP_PAIRS
    else for ((i=1;i<${#o[@]};i++)); do pr="$pr${pr:+,}${o[0]}:${o[$i]}"; done            # first arm vs each other arm
         for ((i=1;i<${#o[@]}-1;i++)); do pr="$pr,${o[$i]}:${o[$((i+1))]}"; done; fi    # then neighbours
    args+=(--pairs "$pr" --kpi-ref "${GAP_KPI_REF:-on=30.11,forces=28.45,overlay=27.88,overlayb=27.88,ovl4=30.14}")
    if [ -n "${GAP_RULES:-}" ]; then cp "$GAP_RULES" "$RES/pd/rules_extra.r$RID.json" && args+=(--rules-extra "/o/rules_extra.r$RID.json"); fi
    docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$RUNS:/n:ro" -v "$K/calib/analysis:/a:ro" -v "$RES/pd:/o" "${mv[@]}" --entrypoint python3 "$IMG" \
      -I /a/gap_attrib.py "${args[@]}" --bs 21-40 --out "/o/gap.r$RID" > "$RES/pd/gap.r$RID.log" 2>&1
    GA_RC=$?; echo "gap_attrib rc=$GA_RC (arms$have) -> $RES/pd/gap.r$RID.md" >> "$RES/pd/all.r$RID.gap.md"
    [ "$GA_RC" = 3 ] && echo "gap_attrib BLOCKED: an unmapped kernel above 1%, or all 'other' above 2% of the step; extend rules (GAP_RULES) and rerun table" >> "$RES/pd/all.r$RID.gap.md"
  else GA_RC=none; echo "gap_attrib not run: fewer than 2 arms with a finalized calib window (${have# })" >> "$RES/pd/all.r$RID.gap.md"; fi
  if [ ${#margs[@]} -gt 0 ]; then
    [ "$MOE_REC" = 1 ] && docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$RUNS:/n:ro" -v "$K/calib/analysis:/a:ro" -v "$RES/pd:/o" --entrypoint python3 "$IMG" \
      -I /a/moe_load.py "${margs[@]}" --out "/o/moe.r$RID" > "$RES/pd/moe.r$RID.log" 2>&1; echo "moe_load rc=$? -> $RES/pd/moe.r$RID.md" >> "$RES/pd/all.r$RID.gap.md"
    docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$RUNS:/n:ro" -v "$K/calib/analysis:/a:ro" -v "$RES/pd:/o" --entrypoint python3 "$IMG" \
      -I /a/kfov_hits.py "${kargs[@]}" --out "/o/kfov.r$RID" > "$RES/pd/kfov.r$RID.log" 2>&1; echo "kfov_hits rc=$? -> $RES/pd/kfov.r$RID.md" >> "$RES/pd/all.r$RID.gap.md"
  fi
  WSTAT=""   # window status of every planned arm run
  local pl; pl=$(plan "$GAP_ARMS")
  for nm in $GAP_ARMS; do local ws=""; for p_ in $pl; do [ "${p_%:*}" = "$nm" ] && ws="$ws${ws:+,}$(wstat "$nm" "${p_#*:}")"; done; WSTAT="$WSTAT${WSTAT:+ }$nm:$ws"; done
  echo "windows=[$WSTAT] failed=[${FAILED# }] dropped=[${DROPPED# }] gap_attrib_rc=$GA_RC" >> "$RES/pd/all.r$RID.gap.md"
  cat "$RES/pd/all.r$RID.gap.md"; [ -f "$RES/pd/gap.r$RID.md" ] && sed -n '/## Gap lines/,/## Phase/p' "$RES/pd/gap.r$RID.md"
}

gate() {  # gate <ovl dir> <gate dir>: forge2's smoke on a fresh node-local copy (GPU 0)
  local G=$2 O=$RES/$(basename "$2"); mkdir -p "$O" "$LOC/overlay"; cp -a "$1" "$G" || return 9
  say "overlay gate on fresh copy $G of $1"
  OVL=$G IMG=$IMG GPU=0 OUT=$O bash "$G/smoke_idx_0523_run.sh" > "$O/gate_driver.log" 2>&1; local rc=$?
  say "gate rc=$rc last: $(tail -1 "$O/gate_driver.log")"
  [ "$rc" = 0 ] && tail -1 "$O/gate_driver.log" | grep -q GATE_PASS
}
moe_check() {  # does the image's SGLang have the expert distribution recorder (server flag + HTTP endpoints)? CPU only
  docker run --rm --name "yihou-dsv41-aklr-moecheck-$(stamp)" ${JOB:+--label spur_job_id=$JOB} --entrypoint bash "$IMG" -c '
    for d in /sgl-workspace/sglang/python/sglang/srt /opt/venv/lib/python3*/site-packages/sglang/srt; do
      [ -f "$d/entrypoints/http_server.py" ] || continue
      grep -q dump_expert_distribution_record "$d/entrypoints/http_server.py" && grep -rqs expert_distribution_recorder_mode "$d/server_args.py" "$d/arg_groups" && { echo "MOE_REC_OK $d"; exit 0; }
    done; echo MOE_REC_MISSING; exit 1' 2>&1 | tail -1
}
OVL_OK=0; RUN_ARMS=""
if [ "$(echo $STEPS)" != table ]; then
  if [ "$MOE_REC" = 1 ]; then m=$(moe_check); say "expert distribution recorder: $m"; [[ "$m" == MOE_REC_OK* ]] || { export MOE_REC=0; say "MOE_REC=0 (image lacks the recorder)"; }; fi
  for a in $GAP_ARMS; do
    case $a in on|forces|p256|onfix) [[ " $STEPS " == *" arms "* ]] && RUN_ARMS="$RUN_ARMS $a" ;;
      *) [[ " $STEPS " == *" overlay "* ]] || continue
         if [ "${GATE:-1}" = 0 ] || gate "$(ovdir "$a")" "$LOC/overlay/gate_${a}_r$RID"; then RUN_ARMS="$RUN_ARMS $a"
         else say "gate of arm $a ($(ovdir "$a")) failed; arm dropped"; DROPPED="$DROPPED $a"; fi ;;
    esac
  done
  RUN_ARMS=$(echo $RUN_ARMS)
fi
post_arm() {  # post_arm <arm> <round>: E2 evidence into <run dir>/calib (host side, after the engines stopped)
  local t R; t=$(tdr "$1" "$2"); R=$RUNS/$t; mkdir -p "$R/calib" 2>/dev/null || return 0
  if isovl "$1" && [ -d "$LOC/overlay/$t" ]; then   # the node-local overlay copy D mounted (chain_env.sh cp -a)
    (cd "$LOC/overlay/$t" && find . -name sparse_mla.py -o -name sparse_mla_decode.py -o -name _ov_smla.py | sort | xargs -r sha256sum) > "$R/calib/ovl_smla_sha256.txt" 2>&1
  fi
  python3 -I "$K/calib/analysis/triton_cache_scan.py" "${FORCE_DRY_LT:-$SGL_LOCAL_ROOT/triton_cache}" --since "$R/aklr_arm.txt" \
    --name sparse_mla --out "$R/calib/triton_smla" > /dev/null 2>&1 || say "triton_cache_scan failed for $t"
  return 0
}
runab() {  # runab <rid> <arm>: one run_ab call (CALIB=1) with every arm's inputs
  CALIB=1 CALIB_LCP=$CAL_LCP SRC_on=$SRC_ON AKLR_MDIR_on=$W/measured_rid6 SRC_forces=$SRC_ON AKLR_MDIR_forces=$W/measured_merged \
    SRC_p256=${P256_SRC:-} AKLR_MDIR_p256=${P256_MDIR:-} SRC_onfix=${ONFIX_SRC:-} AKLR_MDIR_onfix=${ONFIX_MDIR:-} OVL_DIR_overlay=$OVL OVL_DIR_overlayb=$OVL_FB \
    OVL_DIR_ovl2=$OVL_DIR_ovl2 OVL_DIR_ovl3=$OVL_DIR_ovl3 OVL_DIR_ovl4=$OVL_DIR_ovl4 bash "$K/pd/run_ab.sh" "$JOB" all 320 "$1" "$2"
}
if [ -n "$RUN_ARMS" ]; then
  ARMS_STARTED=1; burn stop || fail "burn on GPUs 6,7 did not stop; no engine start"
  SEQ=$(plan "$RUN_ARMS"); say "run sequence: $SEQ"
  for p_ in $SEQ; do a=${p_%:*}; r=${p_#*:}
    say "round $r/$ROUNDS: arm $a (tag $(pfx "$a")$RID$(rs "$r"))"
    runab "$RID$(rs "$r")" "$a"; rc=$?
    if [ "$rc" = 0 ]; then isovl "$a" && OVL_OK=1; else say "arm $a round $r failed (run_ab rc=$rc), see $RES/pd/go_$(pfx "$a")$RID$(rs "$r").log; next arm"; FAILED="$FAILED $a.r$r"; fi
    post_arm "$a" "$r"
  done
  say "arms done${FAILED:+; failed:$FAILED}"
fi

[[ " $STEPS " == *" table "* ]] && table
burn stop
if [[ " $STEPS " == *" table "* ]]; then
  mk=GAP_PASS_DONE; [ "$GA_RC" = 0 ] || mk=GAP_PASS_PARTIAL; [ -n "$FAILED$DROPPED" ] && mk=GAP_PASS_PARTIAL
  for w in $WSTAT; do for x in $(tr ',' ' ' <<< "${w#*:}"); do [ "${x%/*}" -ge 1 ] 2>/dev/null || mk=GAP_PASS_PARTIAL; done; done
else mk=GAP_PASS_DONE; WSTAT="(no table step)"; fi
say "$mk rid=$RID rounds=$ROUNDS arms=[$GAP_ARMS] overlay_ran=$OVL_OK windows=[$WSTAT] failed=[${FAILED# }] dropped=[${DROPPED# }] gap_attrib_rc=$GA_RC"
sync_results   # after the marker (r15: the NFS copy of the log lacked GAP_PASS_DONE because sync ran first)
