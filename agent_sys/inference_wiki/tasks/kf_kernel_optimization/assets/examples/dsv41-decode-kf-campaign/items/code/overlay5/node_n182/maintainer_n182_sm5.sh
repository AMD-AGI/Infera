OWNER_TAG=${OWNER_TAG:-wiki-artifact}   # your own name tag (container prefix / guards)
R=${NODE_SCRATCH:?}/dsv41_decode_kf; N=${NFS_ROOT:?}/dsv41_decode_kf
export KIT_DIR=$R/kit_t3 WORK_DIR=$R/work_t3 CONTAINER=${OWNER_TAG}-dsv41-t3n182 OVL=ab_overlay5 \
  PINNED_DIGEST=sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d
X=moe,indexer,smla,mhc,gemm,topk; XN=moe-indexer-smla-mhc-gemm-topk
cd $WORK_DIR
WAIT_DIR=$WORK_DIR/iterations/abn182d_b32_1_A STOP_HHMM=2359 OSL=32 T3_EXTRA="" bash $KIT_DIR/ab_seq_v2.sh sm5 8:1:$X 32:1:$X 40:1:$X
for B in 8 32 40; do
  echo "== check_hits B$B"
  docker exec $CONTAINER python3 /kit/ab_overlay5/check_hits.py /out/iterations/absm5_b${B}_1_$XN/kfov --b $B \
    --json /out/iterations/absm5_b${B}_1_$XN/check_hits.json 2>&1 | tail -25
done
echo SM5_DONE
