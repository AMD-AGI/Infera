OWNER_TAG=${OWNER_TAG:-wiki-artifact}   # your own name tag (container prefix / guards)
R=${NODE_SCRATCH:?}/dsv41_decode_kf; N=${NFS_ROOT:?}/dsv41_decode_kf; A=$N/t3_abc_20261203/r2_ab
mkdir -p $R/kit_t3/ab_overlay4 && cp -r $A/overlay4_src $R/kit_t3/ab_overlay4/src && cp $A/sitecustomize.py $R/kit_t3/ab_overlay4/
cat $R/kit_t3/ab_overlay4/src/*/COMMIT | tr '\n' ' '; md5sum $R/kit_t3/ab_overlay4/sitecustomize.py
export KIT_DIR=$R/kit_t3 WORK_DIR=$R/work_t3 CONTAINER=${OWNER_TAG}-dsv41-t3n182 \
  PINNED_DIGEST=sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d OVL=ab_overlay4
cd $WORK_DIR && WAIT_DIR=$WORK_DIR/iterations/abn182a_b40_1_A setsid nohup bash $KIT_DIR/ab_seq_v2.sh n182b \
  32:1:mhc,smla,gemm 40:1:mhc,smla,gemm 32:2:A > $N/node/n182_bridge.log 2>&1 < /dev/null &
sleep 2; pgrep -af "ab_seq_v2.sh n182b" | head -1
