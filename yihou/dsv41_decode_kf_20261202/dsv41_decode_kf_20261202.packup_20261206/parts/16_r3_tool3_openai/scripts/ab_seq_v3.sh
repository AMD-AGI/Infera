#!/usr/bin/env bash
# ab_seq_v3 (forge2 12-05, LOO by L) = ab_seq_v2 with items B:K:ARM:L (L in tokens), name ab<TAG>_b<B>_l<L/1024>k_<K>_<arm>. Waits for WAIT_DIR's
# launch_status.json first (the arm still running from the previous runner). Same point args as ab_t3.sh. Deletes nothing.
set -uo pipefail
FAILS=0
TAG=${1:?tag}; shift
S=$KIT_DIR/sglang_inproc/tool3_spec_step/scripts; cd $KIT_DIR/sglang_inproc/tool3_spec_step
L=${L:-131072}; OSL=${OSL:-256}; TAIL=${TAIL:-2048}
[ -n "${WAIT_DIR:-}" ] && until [ -f "$WAIT_DIR/launch_status.json" ]; do sleep 5; done
for it in "$@"; do
  IFS=: read -r B K arm LL <<< "$it"; L=${LL:-131072}; C=$((4 * B)); an=${arm//,/-}; N=ab${TAG}_b${B}_l$((L / 1024))k_${K}_${an}
  if [ "$(date -u +%H%M)" -ge "${STOP_HHMM:-1430}" ]; then echo "$(date -u +%FT%TZ) STOP time, skip $N"; continue; fi
  if [ "$arm" = A ]; then export PREFIX=""
  elif [ "$arm" = C ]; then
    # guard (round-2 15:45Z incident): a missing /cache/aiter_main silently falls back to the image's aiter
    docker exec "$CONTAINER" test -f /cache/aiter_main/aiter/__init__.py -a -d /cache/pyov_c/flydsl \
      || { echo "$(date -u +%FT%TZ) ERROR $N NOT RUN: /cache/aiter_main or /cache/pyov_c missing in $CONTAINER (arm C would silently use the image aiter)"; FAILS=$((FAILS + 1)); continue; }
    export PREFIX="PYTHONPATH=/cache/aiter_main:/cache/pyov_c "
  else export PREFIX="PYTHONPATH=/kit/${OVL:-ab_overlay2} KFOV_OPS=$arm KFOV_REPORT=/out/iterations/$N/kfov "; fi
  echo "$(date -u +%FT%TZ) start $N arm=$arm"
  ARGS_FILES=../presets/t3_nt_d.args bash $S/run_decode.sh "$N" --tp-size 4 --ep-size 4 --enable-dp-attention \
    --batch-size $C --max-running-requests ${MR:-1024} --input-len $L --output-len $OSL --accept-length 3.51 --warmup-steps 3 \
    --synthetic-prefix-tail $TAIL --log-interval 20 ${T3_EXTRA:-}
  rc=$?; RL=$WORK_DIR/iterations/$N/runtime.log
  am=$(grep -ac "under /cache/aiter_main" "$RL" 2>/dev/null); im=$(grep -ac "under /sgl-workspace/aiter" "$RL" 2>/dev/null)
  echo "$(date -u +%FT%TZ) end $N rc=$rc aiter_imports: main=${am:-0} image=${im:-0}"
  if [ "$arm" = C ] && [ "${am:-0}" -eq 0 -o "${im:-0}" -gt 0 ]; then
    echo "$(date -u +%FT%TZ) ERROR $N INVALID: arm C imported the image aiter (main=${am:-0} image=${im:-0})"; FAILS=$((FAILS + 1)); fi
  if [ "$arm" = A ] && [ "${am:-0}" -gt 0 ]; then echo "$(date -u +%FT%TZ) ERROR $N INVALID: arm A imported aiter main"; FAILS=$((FAILS + 1)); fi
done
echo "$(date -u +%FT%TZ) AB_DONE $TAG errors=${FAILS:-0}"
[ "${FAILS:-0}" -eq 0 ]
