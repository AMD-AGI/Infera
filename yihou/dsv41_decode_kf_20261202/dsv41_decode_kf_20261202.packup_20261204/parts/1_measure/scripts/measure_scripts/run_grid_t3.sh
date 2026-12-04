#!/usr/bin/env bash
# tool3 grid on the node (inside the kit layout from sync_kit_nt.sh). One point per (B per rank, L); each point is ONE run
# with a 5-step torch-profiler window at steps PSTART..PSTART+4; step time is read from steps outside that window.
# Usage: run_grid_t3.sh "<B list>" "<L list>" [tag]. Env: KIT_DIR WORK_DIR CONTAINER PINNED_DIGEST, OSL (256), TAIL (2048), PSTART (40).
# Deletes nothing; refuses existing iteration names (run_decode.sh).
set -uo pipefail
BS=${1:?B list}; LS=${2:?L list}; TAG=${3:-g}
S=$KIT_DIR/sglang_inproc/tool3_spec_step/scripts; cd $KIT_DIR/sglang_inproc/tool3_spec_step
OSL=${OSL:-256}; TAIL=${TAIL:-2048}; PSTART=${PSTART:-40}
for L in $LS; do for B in $BS; do
  C=$((4 * B)); N=t3${TAG}_b${B}_l$((L / 1024))k
  echo "$(date -u +%FT%TZ) start $N (C=$C L=$L)"
  ARGS_FILES=../presets/t3_nt_d.args bash $S/run_decode.sh "$N" --tp-size 4 --ep-size 4 --enable-dp-attention \
    --batch-size $C --max-running-requests ${MR:-1024} --input-len $L --output-len $OSL --accept-length 3.51 --warmup-steps 3 \
    --synthetic-prefix-tail $TAIL --log-interval 20 \
    $( [ "${PROF:-1}" = 1 ] && echo "--profile --profile-start-step $PSTART --profile-num-steps 5 --profile-ranks all --profile-top-n 80" ) ${T3_EXTRA:-}
  echo "$(date -u +%FT%TZ) end $N rc=$?"
done; done
