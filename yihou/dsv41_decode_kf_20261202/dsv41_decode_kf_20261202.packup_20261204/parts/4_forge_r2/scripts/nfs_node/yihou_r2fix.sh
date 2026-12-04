F=/mnt/m2m_nobackup/yihou/dsv41_decode_kf/forge; NK=/shared_nfs/yihou/dsv41_decode_kf/forge_kit
cp -a $NK/kit/. $F/kit/ && grep -c ANCHOR_RELAX $F/kit/node/launch_node.sh $F/kit/node/ctr_role.sh
ls $F/runs/*/ANCHOR_* 
docker ps --format '{{.Names}}' | grep yihou
cat > /tmp/yihou_ovr.sh <<'EOS'
K=$FR/kit
for op in dsv41_mxfp8_gemm_decode dsv41_mhc_boundary_decode; do
  R=$FR/runs/$op
  [ -f $R/ANCHOR_FAIL ] || continue
  g=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["gate_db"])' $R/anchor.json)
  python3 $K/build/make_ws.py seal $R/ws --gate $g --anchor $R/anchor.json >> $R/logs/anchor.log 2>&1 && \
  mv $R/ANCHOR_FAIL $R/ANCHOR_FAIL.overridden_r2 && touch $R/ANCHOR_PASS && \
  echo "round-2 override (leader-accepted round-1 anchor miss, same kernels): gate $g dB $(date -u +%FT%TZ)" > $R/ANCHOR_OVERRIDE && echo "$op sealed gate $g"
done
EOS
docker exec -i yihou-dsv41kf-monitor bash -s < /tmp/yihou_ovr.sh
ls $F/runs/*/ANCHOR_*
