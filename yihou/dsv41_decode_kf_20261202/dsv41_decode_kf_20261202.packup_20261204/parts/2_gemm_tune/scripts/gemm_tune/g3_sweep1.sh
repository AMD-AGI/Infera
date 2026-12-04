# driver 1 (container gemmtune recreated with the reduced space mount, GPUs 0-3): wo_b, wq_b, shared down. Deletes nothing.
W=/mnt/m2m_nobackup/yihou/dsv41_decode_kf/gemm_tune; IMAGE=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201
A=/sgl-workspace/aiter; FAM=aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_a32_w32x32; TU=aiter/ops/triton/utils/_triton/tuning
while docker exec yihou-dsv41-gemmtune pgrep -f run_lane.sh >/dev/null; do sleep 15; done
docker stop -t 5 yihou-dsv41-gemmtune >/dev/null; docker rm yihou-dsv41-gemmtune >/dev/null
docker run -d --name yihou-dsv41-gemmtune --network host --ipc host --ulimit core=0 \
  --device /dev/kfd --device /dev/dri --group-add video -e ROCR_VISIBLE_DEVICES=0,1,2,3 -e HOME=/w/home -e TMPDIR=/w/tmp \
  -v $W:/w -v $W/tri_w32x32:$A/$FAM -v $W/kernels.py:$A/$TU/kernels.py -v $W/space_dsv41.py:$A/$TU/space.py:ro --entrypoint sleep $IMAGE infinity >/dev/null
V="6 12 18 24 30 36 42 48 60 72 84 96 108 120 132 144 156 168 180 192 240"
docker exec -d -w $A/$TU -e PYTHONPATH=$A yihou-dsv41-gemmtune bash -c "
  python3 sweep_configs.py gemm_afp8wfp8_a32_w32x32 --N 5120 --K 8192 --M $V --gpu 0 1 2 3 --runs-dir /w/tri_runs/d1 > /w/sweep_5120x8192.log 2>&1;
  python3 sweep_configs.py gemm_afp8wfp8_a32_w32x32 --N 32768 --K 1280 --M $V --gpu 0 1 2 3 --runs-dir /w/tri_runs/d1 > /w/sweep_32768x1280.log 2>&1;
  python3 sweep_configs.py gemm_afp8wfp8_a32_w32x32 --N 5120 --K 2304 --M $V --gpu 0 1 2 3 --runs-dir /w/tri_runs/d1 > /w/sweep_5120x2304.log 2>&1"
sleep 5; docker exec yihou-dsv41-gemmtune pgrep -fa sweep_configs | head -1 | cut -c1-120; cat $W/before/before.lane*.txt | wc -l
