# Re-plan (time budget): kill both sweep drivers (inside our containers, by PID) and relaunch with priority Ms (bin M buckets
# first, served running/rank p50 29-34). Records in --runs-dir are resumed. Deletes nothing.
A=/sgl-workspace/aiter; TU=aiter/ops/triton/utils/_triton/tuning
for c in yihou-dsv41-gemmtune yihou-dsv41-gemmtune2; do docker exec $c bash -c 'for p in $(pgrep -f "sweep_configs.py|harness.py"); do kill $p; done'; done; sleep 10
for c in yihou-dsv41-gemmtune yihou-dsv41-gemmtune2; do docker exec $c pgrep -fa "sweep_configs|harness" | head -2; done
V="240 192 180 168 156 144 132 96 48"; D="200 160 150 140 130 120 110 80 40"
docker exec -d -w $A/$TU -e PYTHONPATH=$A yihou-dsv41-gemmtune bash -c "
  python3 sweep_configs.py gemm_afp8wfp8_a32_w32x32 --N 5120 --K 8192 --M $V --gpu 0 1 2 3 --runs-dir /w/tri_runs/d1 > /w/sweep2_5120x8192.log 2>&1;
  python3 sweep_configs.py gemm_afp8wfp8_a32_w32x32 --N 32768 --K 1280 --M $V --gpu 0 1 2 3 --runs-dir /w/tri_runs/d1 > /w/sweep2_32768x1280.log 2>&1;
  python3 sweep_configs.py gemm_afp8wfp8_a32_w32x32 --N 5120 --K 2304 --M $V --gpu 0 1 2 3 --runs-dir /w/tri_runs/d1 > /w/sweep2_5120x2304.log 2>&1"
docker exec -d -w $A/$TU -e PYTHONPATH=$A yihou-dsv41-gemmtune2 bash -c "
  python3 sweep_configs.py gemm_afp8wfp8_a32_w32x32 --N 4608 --K 5120 --M $V --gpu 0 1 2 3 --runs-dir /w/tri_runs/d2 > /w/sweep2_4608x5120.log 2>&1;
  python3 sweep_configs.py gemm_afp8wfp8_a32_w32x32 --N 1792 --K 5120 --M $V --gpu 0 1 2 3 --runs-dir /w/tri_runs/d2 > /w/sweep2_1792x5120.log 2>&1;
  python3 sweep_configs.py gemm_afp8wfp8_a32_w32x32 --N 1280 --K 5120 --M $D --gpu 0 1 2 3 --runs-dir /w/tri_runs/d2 > /w/sweep2_1280x5120.log 2>&1"
sleep 3; date -u +%T
