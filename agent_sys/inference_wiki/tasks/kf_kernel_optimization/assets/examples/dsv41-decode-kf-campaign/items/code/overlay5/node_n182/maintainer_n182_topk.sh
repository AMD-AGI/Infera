OWNER_TAG=${OWNER_TAG:-wiki-artifact}   # your own name tag (container prefix / guards)
R=${NODE_SCRATCH:?}/dsv41_decode_kf; N=${NFS_ROOT:?}/dsv41_decode_kf
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201
# (1) keep GPUs 0-3 busy: overlay4 B8 + A B40 repeat
export KIT_DIR=$R/kit_t3 WORK_DIR=$R/work_t3 CONTAINER=${OWNER_TAG}-dsv41-t3n182 \
  PINNED_DIGEST=sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d OVL=ab_overlay4
cd $WORK_DIR && setsid nohup bash $KIT_DIR/ab_seq_v2.sh n182c 8:1:mhc,smla,gemm 40:1:A > $N/node/n182_c.log 2>&1 < /dev/null &
# (2) topk build (one-off container, GPU 4 visible for the smoke)
mkdir -p $R/kit_t3/ab_overlay5_topk && cp $N/round2/ab_overlay5_topk/* $R/kit_t3/ab_overlay5_topk/
git -C $R/cache_t3/aiter_main_src rev-parse --short HEAD
setsid nohup docker run --rm --name ${OWNER_TAG}-dsv41-topkbuild --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video -e ROCR_VISIBLE_DEVICES=4 -v $R/kit_t3:/kit:ro -v $R/work_t3:/out -v $R/cache_t3:/cache \
  -e MAIN_SRC=/cache/aiter_main_src -e OV=/kit/ab_overlay5_topk -e DST=/cache/aiter_topk_main -e OUT=/out/topk_main_build \
  -e SMOKE=1 -e HOME=/cache/home --entrypoint bash $IMG /kit/ab_overlay5_topk/build_topk_main.sh \
  > $N/node/n182_topk_build.out 2>&1 < /dev/null &
sleep 5; docker ps --format '{{.Names}}' | grep "${OWNER_TAG}"; pgrep -af "ab_seq_v2.sh n182c" | head -1
