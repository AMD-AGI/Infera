#!/usr/bin/env bash
# force_pass.sh <job> <runid> [steps="prep arms overlay table"]   (node side, via launch.sh <job> force_pass.sh <job> <rid>)
# Force kit (2026-12-08, user): ONE c320 AKLR-on arm with FORCED dispatch of our GEMM (mxfp8_linear@1.0) and smla
# (dsv4_sparse_decode@1.0) kernels, perf-only, on the AKLR 0.5.23 image, next to its controls on the same node:
#   on      (tag aln<rid>) = rid-6 arm aln6: merge 648f7597 (AKLR main 13fecdce + 5 PR heads), AKLR_MEASURED_DIR = rid-6
#           measured schemas, AKLR_DISABLE=0, AKLR_TRACE=all
#   force   (tag afo<rid>) = arm on with merge 7cf8a017 (= 648f7597 + forge2's per-shape preshuffle opt-out 4db3492a) and
#           AKLR_MEASURED_DIR = rid-6 measured dir with the 7 GEMM/smla files replaced by measured_force (every workload
#           accuracy passed, speedup >= 1.05; EDITS.json). No no_workload Point is added.
#   overlay (tag alk<rid>) = alk12: no AKLR, Forge overlay /shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx on D,
#           after forge2's gate (smoke_idx_0523_run.sh, GPU 0) on a fresh node-local copy (GATE=0 skips the gate).
# Markers in the log (the waiter keys on them): FORCE_PASS_DONE / FORCE_PASS_FAIL <why>.
# Writes only under $LOC (node-local) and $FNFS/results/$HOST (sync_results); run dirs under the chain's NFS runs dir
# with NEW tags only (preflight refuses used tags). Never deletes.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
JOB=${1:?job}; RID=${2:?runid}; STEPS=${3:-prep arms overlay table}
mkdir -p "$RES/pd"; LOGF=$RES/force_pass_r$RID.log; exec > >(tee -a "$LOGF") 2>&1
echo $$ > "$RES/force_pass_r$RID.pid"
fail() { say "FORCE_PASS_FAIL $*"; sync_results; exit 1; }
say "force_pass start host=$HOST job=$JOB rid=$RID steps=[$STEPS] kit=$K"

BUN=aklr_force_20261208.bundle
ON_REF=local/dsv41-all-20261205-045150; ON_SHA=648f7597aacf9d247d7300a2e364d95a12c4a883
FO_REF=local/dsv41-all-force-20261208;  FO_SHA=7cf8a017b9548164dc2e2b629ea9e8af5d1c127e
MAIN_SHA=13fecdce7427a2cd26798c05ff2fc6ca1bdc2c95
OVL=${FORCE_DRY_OVL:-/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx}   # FORCE_DRY_*: dry runs only
RUNS=${FORCE_DRY_RUNS:-/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs}
W=$LOC/force_20261208/r$RID          # node-local: checkouts' measured dirs of this pass
SRC_ON=$LOC/src/force_r$RID.on; SRC_FO=$LOC/src/force_r$RID.force

# preflight: every tag/dir this pass would create must be new
for t in aln$RID afo$RID alk$RID; do [ -e "$RUNS/s16-$t-2p1d4-stickyp2-mr1024-m085d084" ] && fail "REFUSE run tag $t already used on NFS; pick another rid"; done
for d in "$W" "$SRC_ON" "$SRC_FO" "$LOC/overlay/gate_force_r$RID"; do [ -e "$d" ] && fail "REFUSE $d exists; pick another rid"; done
[ -f "$FNFS/src/$BUN" ] || fail "no bundle $FNFS/src/$BUN"

until docker image inspect "$IMG" > /dev/null 2>&1; do sleep 20; done; say "image present"
until [ -f "$MODEL/.complete" ]; do sleep 20; done; say "weights staged"
while pgrep -f "combined.sh|after_alk|gate_only.sh|validate_op.sh" > /dev/null; do sleep 20; done
while docker ps --format '{{.Names}}' | grep -qE '^yihou-dsv41-(s16-|idxsmk-|aklr-val-)'; do sleep 20; done
say "node free of other kit passes"

if [[ " $STEPS " == *" prep "* ]]; then
  mkdir -p "$W" "$LOC/src"; cp -n "$FNFS/src/$BUN" "$LOC/src/$BUN" || fail "bundle copy"
  for x in "on:$ON_REF:$SRC_ON:$ON_SHA" "force:$FO_REF:$SRC_FO:$FO_SHA"; do
    IFS=: read -r arm ref dir sha <<< "$x"
    docker run --rm --name "yihou-dsv41-aklr-clone-$arm-r$RID" ${JOB:+--label spur_job_id=$JOB} -v "$LOC:/w" --entrypoint bash "$IMG" -ec "
      git clone -q --branch $ref /w/src/$BUN /w/src/$(basename "$dir")
      cd /w/src/$(basename "$dir"); git config --global --add safe.directory '*'
      echo head \$(git rev-parse HEAD) origin/main \$(git rev-parse origin/main)" > "$W/clone_$arm.txt" 2>&1 || fail "clone $ref: $(tail -3 "$W/clone_$arm.txt")"
    grep -q "^head $sha origin/main $MAIN_SHA\$" "$W/clone_$arm.txt" || fail "clone $arm heads: $(cat "$W/clone_$arm.txt"), want $sha / $MAIN_SHA"
    say "checkout $arm: $(cat "$W/clone_$arm.txt")"
  done
  for m in measured_rid6 measured_merged; do
    cp -a "$FNFS/$m" "$W/$m" || fail "copy $m"
    (cd "$W/$m" && sha256sum -c --quiet "$FNFS/$m.sha256") || fail "sha256 of $m differs from $FNFS/$m.sha256"
  done
  say "measured dirs node-local in $W (sha256 ok)"
fi

if [[ " $STEPS " == *" arms "* ]]; then
  SRC_on=$SRC_ON AKLR_MDIR_on=$W/measured_rid6 SRC_force=$SRC_FO AKLR_MDIR_force=$W/measured_merged \
    bash "$K/pd/run_ab.sh" "$JOB" all 320 "$RID" "on force" || fail "arm on/force (run_ab rc=$?), see $RES/pd/go_aln$RID.log go_afo$RID.log"
  say "arms on, force done -> $RES/pd/all.r$RID.on-force.md"
fi

OVL_OK=0
if [[ " $STEPS " == *" overlay "* ]]; then
  if [ "${GATE:-1}" != 0 ]; then
    G=$LOC/overlay/gate_force_r$RID; O=$RES/gate_force_r$RID; mkdir -p "$O" "$LOC/overlay"; cp -a "$OVL" "$G" || fail "copy of $OVL to $G"
    say "overlay gate on fresh copy $G; _ov_topk.py md5 $(md5sum < "$G/ab_overlay6/_ov_topk.py" | cut -c1-12) (alk12 ran 65510dac)"
    OVL=$G IMG=$IMG GPU=0 OUT=$O bash "$G/smoke_idx_0523_run.sh" > "$O/gate_driver.log" 2>&1; rc=$?
    say "gate rc=$rc last: $(tail -1 "$O/gate_driver.log")"
    [ "$rc" = 0 ] && tail -1 "$O/gate_driver.log" | grep -q GATE_PASS || fail "overlay gate failed; arm overlay not run (on/force results stand)"
  fi
  OVL_DIR=$OVL bash "$K/pd/run_ab.sh" "$JOB" all 320 "$RID" overlay || fail "arm overlay (run_ab rc=$?), see $RES/pd/go_alk$RID.log"
  OVL_OK=1; say "arm overlay done -> $RES/pd/all.r$RID.overlay.md"
fi

if [[ " $STEPS " == *" table "* ]]; then
  a=(); dirs=()
  for x in n:on fo:force k:overlay; do
    case ${x%%:*} in fo) t=s16-afo$RID-2p1d4-stickyp2-mr1024-m085d084 ;; *) t=s16-al${x%%:*}$RID-2p1d4-stickyp2-mr1024-m085d084 ;; esac
    [ -f "$RUNS/$t-c320/bench/inferencex_result.json" ] && { a+=("${x##*:}=/n/$t-c320/bench/inferencex_result.json"); dirs+=("/n/$t"); }
  done
  { echo "# force pass r$RID on $HOST, c320, arms: on / force / overlay"; echo
    docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$RUNS:/n:ro" -v "$K/pd:/k:ro" --entrypoint python3 "$IMG" /k/compare.py "${a[@]}"; echo
    docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$RUNS:/n:ro" -v "$K/pd:/k:ro" --entrypoint python3 "$IMG" /k/decode_steps_b20.py "${dirs[@]}"
  } > "$RES/pd/all.r$RID.3way.md" 2>&1
  cat "$RES/pd/all.r$RID.3way.md"
fi
sync_results; say "FORCE_PASS_DONE rid=$RID overlay_ran=$OVL_OK"
