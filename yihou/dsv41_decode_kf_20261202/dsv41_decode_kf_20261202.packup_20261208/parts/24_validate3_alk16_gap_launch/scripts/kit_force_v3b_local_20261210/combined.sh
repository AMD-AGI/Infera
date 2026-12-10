#!/usr/bin/env bash
# Combined pass on the node (user plan 12-04): after node_prep.sh has pulled the image,
#   1. aklr validate --base origin/main --validators audit,bench over every new schema of local/dsv41-all (all 8 GPUs);
#   2. wait for the weights (node_prep), then the native smoke of the PD chain (no AKLR; stop here if it does not serve);
#   3. ONE c320 A/B: off = AKLR_DISABLE=<all PR contract ids>, on = all enabled; AKLR_TRACE=all in both arms.
# Usage: combined.sh <job> [steps="validate smoke ab"] [runid=1]
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
JOB=${1:?job}; STEPS=${2:-validate smoke ab}; RID=${3:-1}
mkdir -p "$RES"; exec > >(tee -a "$RES/combined.log") 2>&1
say "combined pass steps=[$STEPS] runid=$RID host=$HOST"
until docker image inspect "$IMG" > /dev/null 2>&1; do sleep 20; done; say "image present (node_prep pulled it)"
# Preflight (12-04 v3-221: smoke tag nax1 reused a v3-136 run dir -> stale s3.log -> 18 min idle): every run dir this pass
# would create must not exist yet on NFS; refuse before doing anything else.
RUNS=/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs; taken=()
[[ " $STEPS " == *" smoke "* ]] && cand="nax$RID" || cand=""
[[ " $STEPS " == *" ab "* ]] && cand="$cand alf$RID aln$RID alm$RID"
[[ " $STEPS " == *" overlay "* ]] && cand="$cand alk$RID"
for t in $cand; do [ -e "$RUNS/s16-$t-2p1d4-stickyp2-mr1024-m085d084" ] && taken+=("$t"); done
if (( ${#taken[@]} )); then say "REFUSE: run id $RID already used on NFS (${taken[*]}); pick an unused run id"; exit 9; fi
if [[ " $STEPS " == *" validate "* ]]; then
  bash "$K/validate_op.sh" "${OPSET:-all}" pr 0,1,2,3,4,5,6,7 "${PR_AITER:-stack}"; say "validate rc=$?"
fi
if [[ " $STEPS " == *" smoke "* ]]; then
  until [ -f "$MODEL/.complete" ]; do sleep 30; done; say "weights staged"
  bash "$K/pd/run_ab.sh" "$JOB" native 0 "$RID" native || { say "STOP: native smoke arm failed (rc=$?)"; sync_results; exit 2; }
  f=/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-nax$RID-2p1d4-stickyp2-mr1024-m085d084/smoke.json
  if grep -q '"choices"' "$f" 2>/dev/null; then say "native smoke OK: $(head -c 300 "$f")"
  else say "STOP: native smoke failed on the AKLR image (see run dir s16-nax$RID-...)"; sync_results; exit 2; fi
fi
if [[ " $STEPS " == *" ab "* ]]; then
  # never overlap a running validation (its timings): wait until no yihou-dsv41-aklr-val-* container is up
  while docker ps --format "{{.Names}}" | grep -q "^yihou-dsv41-aklr-val-"; do sleep 30; done; say "no validation running"
  # the engines need the staged weights (v3-158 aln4 stopped "model incomplete" 24 s before node_prep finished the copy)
  until [ -f "$MODEL/.complete" ]; do sleep 10; done; say "weights staged; A/B starts"
  bash "$K/pd/run_ab.sh" "$JOB" "${OPSET:-all}" 320 "$RID" "${ARMS:-off on}" || { say "STOP: A/B arm failed (rc=$?)"; sync_results; exit 3; }
  say "A/B done"
  # Arm off also disables main's schemas of the same contracts (fused_moe@1.0 ...): if the on arm served any non-PR
  # schema on D, run arm main (AKLR main 61fb0fce, all enabled) so the PRs' own effect = on vs main.
  r=$RES/pd/${OPSET:-all}.r$RID.$(echo "${ARMS:-off on}" | tr ' ' '-').md
  if [ "${NO_MAIN:-0}" != 1 ] && grep -q -- '-> run arm main' "$r"; then
    say "on arm served main schemas on D -> arm main"
    bash "$K/pd/run_ab.sh" "$JOB" "${OPSET:-all}" 320 "$RID" main || { say "STOP: arm main failed (rc=$?)"; sync_results; exit 4; }
    N=/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs; a=()
    for x in f:off n:on m:main; do t=s16-al${x%%:*}$RID-2p1d4-stickyp2-mr1024-m085d084-c320; [ -f "$N/$t/bench/inferencex_result.json" ] && a+=("${x##*:}=/n/$t/bench/inferencex_result.json"); done
    docker run --rm --label "spur_job_id=$JOB" -v "$N:/n:ro" -v "$K/pd:/k:ro" --entrypoint python3 "$IMG" /k/compare.py "${a[@]}" > "$RES/pd/${OPSET:-all}.r$RID.3way.md" 2>&1
    cat "$RES/pd/${OPSET:-all}.r$RID.3way.md"
  fi
fi
if [[ " $STEPS " == *" overlay "* ]]; then
  # arm overlay (user 12-05): no AKLR on D, the Forge round-3 overlay set OVL_DIR on D only; then the 4-way table
  [ -n "${OVL_DIR:-}" ] || { say "STOP: overlay step needs OVL_DIR"; sync_results; exit 5; }
  # wait for any other combined pass on this node (e.g. rid 6 between its arms), then for no PD container
  while pgrep -f "combined.sh" | grep -vx "$$" | grep -q .; do sleep 20; done
  while docker ps --format "{{.Names}}" | grep -q "^yihou-dsv41-s16-"; do sleep 20; done
  bash "$K/pd/run_ab.sh" "$JOB" "${OPSET:-all}" 320 "$RID" overlay || { say "STOP: overlay arm failed (rc=$?)"; sync_results; exit 5; }
  N=/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs; a=()
  for x in f:off n:on m:main k:overlay; do t=s16-al${x%%:*}$RID-2p1d4-stickyp2-mr1024-m085d084-c320; [ -f "$N/$t/bench/inferencex_result.json" ] && a+=("${x##*:}=/n/$t/bench/inferencex_result.json"); done
  docker run --rm --label "spur_job_id=$JOB" -v "$N:/n:ro" -v "$K/pd:/k:ro" --entrypoint python3 "$IMG" /k/compare.py "${a[@]}" > "$RES/pd/${OPSET:-all}.r$RID.4way.md" 2>&1
  cat "$RES/pd/${OPSET:-all}.r$RID.4way.md"
fi
sync_results; say "combined pass done"
