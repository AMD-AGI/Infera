# before-table: installed-config time per (N,K,M) with verify_configs.py, 4 GPU lanes in parallel. Deletes nothing.
W=/mnt/m2m_nobackup/yihou/dsv41_decode_kf/gemm_tune; mkdir -p $W/before
cat > $W/before/run_lane.sh <<'EOS'
A=/sgl-workspace/aiter; cd $A/aiter/ops/triton/utils/_triton/tuning; export PYTHONPATH=$A HIP_VISIBLE_DEVICES=$1; shift
TAG=${TAG:-before}
while read N K Ms; do for M in $Ms; do
  o=$(timeout 300 python3 verify_configs.py gemm_afp8wfp8_a32_w32x32 --M $M --N $N --K $K 2>&1)
  t=$(echo "$o" | grep -oE "^time: [0-9.]+" | awk '{print $2}'); c=$(echo "$o" | grep "^config:" | cut -c9-); tu=$(echo "$o" | grep -oE "is_tuned \w+")
  echo "$N $K $M $t $tu $c" >> /w/before/$TAG.lane$HIP_VISIBLE_DEVICES.txt
done; done
EOS
V="6 12 18 24 30 36 42 48 60 72 84 96 108 120 132 144 156 168 180 192 240"; D="5 10 15 20 25 30 35 40 50 60 70 80 90 100 110 120 130 140 150 160 200"
printf "5120 8192 $V\n1792 5120 $V\n" > $W/before/l0.txt
printf "4608 5120 $V\n4096 1280 $V\n" > $W/before/l1.txt
printf "32768 1280 $V\n1280 5120 $D\n" > $W/before/l2.txt
printf "5120 2304 $V\n25600 6144 $V\n" > $W/before/l3.txt
for g in 0 1 2 3; do docker exec -d yihou-dsv41-gemmtune bash -c "bash /w/before/run_lane.sh $g < /w/before/l$g.txt > /w/before/lane$g.log 2>&1"; done
sleep 30; cat $W/before/before.lane*.txt 2>/dev/null | head
