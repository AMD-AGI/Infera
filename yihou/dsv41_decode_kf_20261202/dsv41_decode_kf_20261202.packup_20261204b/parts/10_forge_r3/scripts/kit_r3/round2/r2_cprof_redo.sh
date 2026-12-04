#!/bin/bash
# Round 2: redo of the A-vs-C kernel profile (the 15:37Z one was INVALID: arm C ran the image's aiter). ON the node (host),
# from a node-local copy. usage: r2_cprof_redo.sh GPUS(4 comma-separated, free) [TAG]
# Stages aiter main + flydsl 0.5.5 into the tool3 cache ON THE HOST (root container), creates yihou-dsv41-t3prof2 on GPUS,
# runs B32 L128k profiled arms A then C with ab_seq_v2.sh (C fails loudly without /cache/aiter_main; per-arm aiter import
# counts logged), kernel tables -> NFS t3_abc_20261203/r2_profile_redo, then stops/removes its container. Deletes nothing else.
set -uo pipefail
GPUS_ARG=${1:?gpus e.g. 4,5,6,7}; TAG=${2:-prof2}
R=/mnt/m2m_nobackup/yihou/dsv41_decode_kf; F=$R/forge; N=/shared_nfs/yihou/dsv41_decode_kf
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201
OUT=$N/t3_abc_20261203/r2_profile_redo; mkdir -p "$OUT"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/redo.log"; }
export KIT_DIR=$R/kit_t3 WORK_DIR=$R/work_t3 CACHE_DIR=$R/cache_t3 MODEL_DIR=$R/models/DeepSeek-V4.1-Flash \
  CONTAINER=yihou-dsv41-t3prof2 IMAGE=$IMG PINNED_DIGEST=sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d \
  GPUS=$GPUS_ARG PIDHOST=0
cp "$N/forge_kit/kit/round2/ab_seq_v2.sh" "$KIT_DIR/ab_seq_v2.sh"
docker run --rm -v $F:$F -v $CACHE_DIR:$CACHE_DIR --entrypoint bash $IMG -c \
  "[ -d $CACHE_DIR/aiter_main ] || cp -a $F/aiter_main $CACHE_DIR/aiter_main; [ -d $CACHE_DIR/pyov_c ] || cp -a $F/pyov_c $CACHE_DIR/pyov_c; ls $CACHE_DIR/aiter_main/aiter/jit/*.so | wc -l"
bash $KIT_DIR/sglang_inproc/tool3_spec_step/scripts/create_container.sh >> "$OUT/redo.log" 2>&1
docker exec $CONTAINER test -f /cache/aiter_main/aiter/__init__.py || { say "ERROR /cache/aiter_main missing in $CONTAINER"; exit 2; }
say "start A/C profile on GPUs $GPUS_ARG"
cd "$WORK_DIR"
T3_EXTRA="--profile --profile-start-step 40 --profile-num-steps 5 --profile-ranks all --profile-top-n 80" STOP_HHMM=2400 \
  bash $KIT_DIR/ab_seq_v2.sh $TAG 32:1:A 32:2:C >> "$OUT/redo.log" 2>&1; rc=$?
for a in A C; do
  d=$WORK_DIR/iterations/ab${TAG}_b32_$([ $a = A ] && echo 1_A || echo 2_C)
  python3 $KIT_DIR/kernel_table.py --steps 5 --top 80 --json "$OUT/kernels_$a.json" $d/profile/*.trace.json.gz > "$OUT/kernels_$a.txt" 2>&1 \
    || say "kernel_table $a failed"
  (cd $WORK_DIR/iterations && find "$(basename $d)" -type f -size -5M | tar -cf - -T - | tar -xf - -C "$OUT")
done
docker stop -t 10 $CONTAINER > /dev/null; docker rm $CONTAINER > /dev/null
say "done rc=$rc (ab_seq_v2 errors -> rc != 0); tables in $OUT"
