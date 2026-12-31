OWNER_TAG=${OWNER_TAG:-wiki-artifact}   # your own name tag (container prefix / guards)
R=${NODE_SCRATCH:?}/dsv41_decode_kf; N=${NFS_ROOT:?}/dsv41_decode_kf; IMG=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201
ls -la $R/cache_t3/aiter_topk_main/meta/.staged_ok 2>&1 | tail -1
# build_topk_main.sh sets AITER_JIT_DIR=$DST/jit, so aiter's import looks for module_aiter_core there and tries to build it
# from the topk-only meta csrc (fails). Seed $DST/jit with the image's prebuilt modules first (copies; image untouched).
setsid nohup docker run --rm --name ${OWNER_TAG}-dsv41-topkbuild2 --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video -e ROCR_VISIBLE_DEVICES=4 -v $R/kit_t3:/kit:ro -v $R/work_t3:/out -v $R/cache_t3:/cache \
  -e MAIN_SRC=/cache/aiter_main_src -e OV=/kit/ab_overlay5_topk -e DST=/cache/aiter_topk_main -e OUT=/out/topk_main_build2 \
  -e SMOKE=1 -e HOME=/cache/home --entrypoint bash $IMG -c \
  "mkdir -p /cache/aiter_topk_main/jit && cp -n /sgl-workspace/aiter/aiter/jit/*.so /cache/aiter_topk_main/jit/ && ls /cache/aiter_topk_main/jit/*.so | wc -l && bash /kit/ab_overlay5_topk/build_topk_main.sh" \
  > $N/node/n182_topk_build2.out 2>&1 < /dev/null &
sleep 60; grep -E "^== |SHIM_LOAD|built|error|Error" $N/node/n182_topk_build2.out | head -12
