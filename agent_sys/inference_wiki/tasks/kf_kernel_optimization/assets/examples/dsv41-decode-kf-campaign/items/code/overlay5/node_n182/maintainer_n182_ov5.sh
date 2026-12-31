OWNER_TAG=${OWNER_TAG:-wiki-artifact}   # your own name tag (container prefix / guards)
R=${NODE_SCRATCH:?}/dsv41_decode_kf; N=${NFS_ROOT:?}/dsv41_decode_kf; IMG=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201
date -u +%T; pgrep -af "ab_seq_v2.sh" | grep -v pgrep | cut -c1-80
mkdir -p $R/kit_t3/ab_overlay5 && cp -r $N/round2/ab_overlay5_stage/. $R/kit_t3/ab_overlay5/
for d in $R/kit_t3/ab_overlay5/root_r2/src/*/; do r=$(basename $d); echo "$r $(cat $d/COMMIT 2>/dev/null) vs mine $(cat $R/forge/ab_overlay5/src/$r/COMMIT) diff: $(diff -rq -x COMMIT -x CHANGED_FILES.txt -x rebuild_report.json -x '.git' $d $R/forge/ab_overlay5/src/$r 2>&1 | wc -l)"; done
# keep GPUs 0-3 busy: one A at B32
export KIT_DIR=$R/kit_t3 WORK_DIR=$R/work_t3 CONTAINER=${OWNER_TAG}-dsv41-t3n182 PINNED_DIGEST=sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d
cd $WORK_DIR && setsid nohup bash $KIT_DIR/ab_seq_v2.sh n182d 32:1:A > $N/node/n182_d.log 2>&1 < /dev/null &
# 4.1 GPU unit smoke on GPU 4 (one-off container, same mounts as the tool3 container)
setsid nohup docker run --rm --name ${OWNER_TAG}-dsv41-smoke5 --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  -e ROCR_VISIBLE_DEVICES=4 -v $R/kit_t3:/kit:ro -v $R/work_t3:/out -v $R/cache_t3:/cache -e HOME=/cache/home \
  --entrypoint bash $IMG -c "cd /out && PYTHONPATH=/kit/ab_overlay5 KFOV_OPS=moe,indexer,smla,mhc,gemm,topk KFOV_REPORT=/out/smoke5/kfov HIP_VISIBLE_DEVICES=0 python3 /kit/ab_overlay5/smoke_kfov5.py" \
  > $N/node/n182_smoke5.log 2>&1 < /dev/null &
sleep 3; docker ps --format '{{.Names}}' | grep "${OWNER_TAG}"
