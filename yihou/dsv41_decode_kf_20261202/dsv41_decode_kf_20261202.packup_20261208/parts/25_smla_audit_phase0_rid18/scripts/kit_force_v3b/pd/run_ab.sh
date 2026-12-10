#!/bin/bash
# run_ab.sh <job> <op> [conc=320] [runid=1] [arms="off on"; "on off" = reversed replicate; add "main" = AKLR main 61fb0fce enabled; "native" = chain alone] (node side, via launch.sh pd/run_ab.sh ...): the AKLR e2e A/B of ONE
# op on the whole node, arms run one after the other with the same commands (go_cru_aklr.sh), then the comparison:
# AgentX table (compare.py: tok/s/GPU, TPOT/ITL p50/p90, interactivity, TTFT ...) + D decode step by #running-req bin
# (decode_steps_b20.py: 1-20, 21-40, ...; accept len) -> $RES/pd/<op>.r<runid>.md (synced to NFS).
JOB=${1:?job}; OP=${2:?op}; CONC=${3:-320}; RID=${4:-1}; ARMS=${5:-off on}
KS=$(cd "$(dirname "$0")" && pwd); source "$KS/../env.sh"
# gap kit (kit_force_v3, 2026-12-09): tags g<x><rid> for every arm (on gn, forces gs, overlay gk, overlayb gb = overlay with
# the fallback overlay dir, p256 gp, force gf); arm overlayb runs go_cru_aklr.sh arm overlay.
# v3b (12-10): overlay arms ovl2 / ovl3 / ovl4 (tags k2 / k3 / k4 <rid>) = arm overlay with OVL_DIR_<arm> (per-arm overlay dir)
tg() { case $1 in on) echo "gn$RID" ;; forces) echo "gs$RID" ;; overlay) echo "gk$RID" ;; overlayb) echo "gb$RID" ;; p256) echo "gp$RID" ;; force) echo "gf$RID" ;;
  onfix) echo "gm$RID" ;; ovl2) echo "k2$RID" ;; ovl3) echo "k3$RID" ;; ovl4) echo "k4$RID" ;; *) echo "gx$RID" ;; esac; }  # node tag <= 6 chars
garm() { case $1 in overlayb|ovl2|ovl3|ovl4) echo overlay ;; onfix) echo forces ;; *) echo "$1" ;; esac; }  # onfix = arm forces with SRC_onfix + AKLR_MDIR_onfix
N=${FORCE_DRY_RUNS:-/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs}; mkdir -p "$RES/pd"; O=$RES/pd/$OP.r$RID.${ARMS// /-}.md
for arm in $ARMS; do
  tag=$(tg $arm)
  echo "$(ts) run_ab: $OP arm=$arm tag=$tag"
  # force kit: per-arm checkout / measured dir (SRC_<arm>, AKLR_MDIR_<arm> for on, forces, force); unset -> the old behaviour
  sv=SRC_$arm; mv=AKLR_MDIR_$arm; ov=OVL_DIR_$arm
  SRC=${!sv:-${SRC:-}} AKLR_MDIR=${!mv:-${AKLR_MDIR:-}} OVL_DIR=${!ov:-${OVL_DIR:-}} bash "$KS/go_cru_aklr.sh" "$JOB" "$tag" "$OP" "$(garm $arm)" "$CONC" > "$RES/pd/go_$tag.log" 2>&1; rc=$?
  echo "$(ts) run_ab: $OP arm=$arm rc=$rc $(tail -n 2 "$N/s16-$tag-2p1d4-stickyp2-mr1024-m085d084/s3.log" 2>/dev/null | tr '\n' ' ')"
  if [ "$rc" != 0 ]; then echo "$(ts) run_ab: STOP, arm $arm failed (rc=$rc); see $RES/pd/go_$tag.log"; sync_results; exit "$rc"; fi
done
args=(); dirs=()
for arm in $ARMS; do t=s16-$(tg $arm)-2p1d4-stickyp2-mr1024-m085d084; f=$N/$t-c$CONC/bench/inferencex_result.json
  [ -f "$f" ] && args+=("$arm=/n/$t-c$CONC/bench/inferencex_result.json"); dirs+=("/n/$t"); done
{ echo "# AKLR e2e $OP run $RID, c$CONC, AKLR image, arms: $ARMS"; for arm in $ARMS; do cat "$N/s16-$(tg $arm)-2p1d4-stickyp2-mr1024-m085d084/aklr_arm.txt" 2>/dev/null | head -1; done
  echo; docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$N:/n:ro" -v "$KS:/k:ro" --entrypoint python3 "$IMG" /k/compare.py "${args[@]}"
  echo; docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$N:/n:ro" -v "$KS:/k:ro" --entrypoint python3 "$IMG" /k/decode_steps_b20.py "${dirs[@]}"
  for arm in $ARMS; do d=s16-$(tg $arm)-2p1d4-stickyp2-mr1024-m085d084; ids=$(grep -o 'ids=[^ ]*' "$N/$d/aklr_arm.txt" 2>/dev/null | head -1 | cut -d= -f2)
    [ "$ids" = main ] && ids=""
    new=$(grep -o '^new_schemas=.*' "$N/$d/aklr_arm.txt" 2>/dev/null | cut -d= -f2)
    if [ "$(garm $arm)" = overlay ]; then
      echo; echo "## overlay serving proof, arm overlay (KFOV_REPORT state files in d0/kfov)"; ls -la "$N/$d/d0/kfov" 2>&1 | head -40
      if [ -f "$LOC/overlay/$d/summarize.py" ]; then docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$N:/n:ro" -v "$LOC/overlay/$d:/o:ro" --entrypoint python3 "$IMG" /o/summarize.py "/n/$d/d0/kfov"
      else for f in "$N/$d/d0/kfov"/*; do [ -f "$f" ] && { echo "### $(basename "$f")"; head -c 4000 "$f"; echo; }; done; fi
      continue
    fi
    echo; echo "## AKLR serving on D, arm $arm (AKLR_TRACE, distinct points per process)"
    docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$N:/n:ro" -v "$KS:/k:ro" --entrypoint python3 "$IMG" /k/trace_summary.py "/n/$d/d0/server.log" "$ids" "$new"; done
} > "$O" 2>&1
cat "$O"; sync_results
