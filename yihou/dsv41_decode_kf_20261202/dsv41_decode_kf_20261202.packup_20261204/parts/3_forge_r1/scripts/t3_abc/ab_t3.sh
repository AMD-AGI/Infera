#!/usr/bin/env bash
# Offline tool3 A/B of the KF best-commit overlay (ab_overlay/sitecustomize.py) on v3-233, GPUs 0-3, L 128k.
# Per B (per rank) one mirrored sequence: arms in ARMS order, then reversed (A ... X | X ... A), each arm one tool3 run
# (no profiler; MIRROR=0: ARMS order only). Arm "A" = no overlay; "C" = aiter main drop-in (/cache/aiter_main); any other arm = KFOV_OPS list (e.g. mhc,smla,gemm). Deletes nothing.
# Usage: ab_t3.sh "<B list>" "<arm list>" TAG     arm list e.g. "A mhc,smla,gemm mhc smla gemm"
# Env: KIT_DIR WORK_DIR CONTAINER PINNED_DIGEST (exported by the caller), L (131072), OSL (256), TAIL (2048).
set -uo pipefail
BS=${1:?B list}; ARMS=(${2:?arm list}); TAG=${3:?tag}
S=$KIT_DIR/sglang_inproc/tool3_spec_step/scripts; cd $KIT_DIR/sglang_inproc/tool3_spec_step
L=${L:-131072}; OSL=${OSL:-256}; TAIL=${TAIL:-2048}
REV=(); if [ "${MIRROR:-1}" = 1 ]; then for ((i=${#ARMS[@]}-1; i>=0; i--)); do REV+=("${ARMS[$i]}"); done; fi
for B in $BS; do
  C=$((4 * B)); k=0
  for arm in "${ARMS[@]}" "${REV[@]}"; do
    k=$((k + 1)); an=${arm//,/-}
    N=ab${TAG}_b${B}_${k}_${an}
    if [ "$arm" = A ]; then export PREFIX=""
    elif [ "$arm" = C ]; then export PREFIX="PYTHONPATH=/cache/aiter_main:/cache/pyov_c "   # aiter main 826369e9a + flydsl 0.5.5
    else
      export PREFIX="PYTHONPATH=/kit/${OVL:-ab_overlay2} KFOV_OPS=$arm KFOV_REPORT=/out/iterations/$N/kfov "; fi
    echo "$(date -u +%FT%TZ) start $N arm=$arm"
    ARGS_FILES=../presets/t3_nt_d.args bash $S/run_decode.sh "$N" --tp-size 4 --ep-size 4 --enable-dp-attention \
      --batch-size $C --max-running-requests ${MR:-1024} --input-len $L --output-len $OSL --accept-length 3.51 --warmup-steps 3 \
      --synthetic-prefix-tail $TAIL --log-interval 20 ${T3_EXTRA:-}
    echo "$(date -u +%FT%TZ) end $N rc=$?"
  done
done
echo "$(date -u +%FT%TZ) AB_DONE $TAG"
