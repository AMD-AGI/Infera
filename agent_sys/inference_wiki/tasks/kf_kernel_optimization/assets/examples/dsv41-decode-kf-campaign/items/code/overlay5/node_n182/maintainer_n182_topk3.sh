OWNER_TAG=${OWNER_TAG:-wiki-artifact}   # your own name tag (container prefix / guards)
R=${NODE_SCRATCH:?}/dsv41_decode_kf; N=${NFS_ROOT:?}/dsv41_decode_kf; IMG=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201
docker run --rm --name ${OWNER_TAG}-dsv41-topksmoke --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  -e ROCR_VISIBLE_DEVICES=4 -v $R/kit_t3:/kit:ro -v $R/work_t3:/out -v $R/cache_t3:/cache -e HOME=/cache/home --entrypoint bash $IMG -c '
set -uo pipefail
J=/cache/aiter_topk_main/jit; MD=module_moe_topk_kfmain; OV=/kit/ab_overlay5_topk
# build_topk_main.sh step 4 died here: `nm -D --defined-only | grep -q` under pipefail -> nm SIGPIPE (141) -> false negative
n=$(nm -D --defined-only $J/$MD.so | grep -c "PyInit_$MD"); echo "PyInit symbols: $n"
cd /tmp && PYTHONPATH=$OV KFOV_TOPK_SO=$J/$MD.so python3 -c "import json, _ov_topk as T; E=T.load_entry(); T._load_so(E.path); print(\"SHIM_LOAD_OK\", json.dumps(T.INFO))" 2>&1 | grep -v "^\[aiter\]"
cd /tmp && PYTHONPATH=$OV KFOV_TOPK_SO=$J/$MD.so HIP_VISIBLE_DEVICES=0 python3 $OV/smoke_topk_main.py --out /out/topk_main_build2/smoke_topk_main.json 2>&1 | grep -v "^\[aiter\]" | tail -15
' > $N/node/n182_topk_smoke.out 2>&1
cat $N/node/n182_topk_smoke.out | tail -20; echo ====; cat $R/work_t3/topk_main_build2/smoke_topk_main.json 2>&1 | head -c 2500
