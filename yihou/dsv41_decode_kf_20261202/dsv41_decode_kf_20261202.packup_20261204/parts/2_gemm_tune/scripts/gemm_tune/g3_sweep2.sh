# driver 2 (container gemmtune2, GPUs 4-7): gate_up 4608x5120, wqkv_a 1792x5120, then draft wq_a 1280x5120. Deletes nothing.
A=/sgl-workspace/aiter; TU=aiter/ops/triton/utils/_triton/tuning
V="6 12 18 24 30 36 42 48 60 72 84 96 108 120 132 144 156 168 180 192 240"; D="5 10 15 20 25 30 35 40 50 60 70 80 90 100 110 120 130 140 150 160 200"
docker exec -d -w $A/$TU -e PYTHONPATH=$A yihou-dsv41-gemmtune2 bash -c "
  python3 sweep_configs.py gemm_afp8wfp8_a32_w32x32 --N 4608 --K 5120 --M $V --gpu 0 1 2 3 --runs-dir /w/tri_runs/d2 > /w/sweep_4608x5120.log 2>&1;
  python3 sweep_configs.py gemm_afp8wfp8_a32_w32x32 --N 1792 --K 5120 --M $V --gpu 0 1 2 3 --runs-dir /w/tri_runs/d2 > /w/sweep_1792x5120.log 2>&1;
  python3 sweep_configs.py gemm_afp8wfp8_a32_w32x32 --N 1280 --K 5120 --M $D --gpu 0 1 2 3 --runs-dir /w/tri_runs/d2 > /w/sweep_1280x5120.log 2>&1"
sleep 5; docker exec yihou-dsv41-gemmtune2 pgrep -fa sweep_configs | head -2
