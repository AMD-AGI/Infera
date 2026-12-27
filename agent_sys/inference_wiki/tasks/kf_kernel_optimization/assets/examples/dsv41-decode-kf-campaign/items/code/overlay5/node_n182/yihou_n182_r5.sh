OWNER_TAG=${OWNER_TAG:-wiki-artifact}   # your own name tag (container prefix / guards)
R=${NODE_SCRATCH:?}/dsv41_decode_kf; N=${NFS_ROOT:?}/dsv41_decode_kf
export KIT_DIR=$R/kit_t3 WORK_DIR=$R/work_t3 CONTAINER=${OWNER_TAG}-dsv41-t3n182 OVL=ab_overlay5 \
  PINNED_DIGEST=sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d
X=moe,indexer,smla,mhc,gemm,topk
cd $WORK_DIR && STOP_HHMM=2359 bash $KIT_DIR/ab_seq_v2.sh r5 8:1:A 8:2:$X 32:1:$X 32:2:A 32:3:A 32:4:$X 40:1:$X 40:2:A \
  32:5:A 32:6:indexer,smla,mhc,gemm,topk 32:7:moe,smla,mhc,gemm,topk 32:8:moe,indexer,mhc,gemm,topk \
  32:9:moe,indexer,smla,gemm,topk 32:10:moe,indexer,smla,mhc,topk 32:11:moe,indexer,smla,mhc,gemm 32:12:A
echo R5_RUNNER_DONE
