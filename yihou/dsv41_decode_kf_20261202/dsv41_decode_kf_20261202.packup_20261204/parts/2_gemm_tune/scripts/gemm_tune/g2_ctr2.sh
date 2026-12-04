W=/mnt/m2m_nobackup/yihou/dsv41_decode_kf/gemm_tune; IMAGE=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201
A=/sgl-workspace/aiter; FAM=aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_a32_w32x32; TU=aiter/ops/triton/utils/_triton/tuning
cp /shared_nfs/yihou/dsv41_decode_kf/gemm_tune_src/space_dsv41.py.patch $W/
docker exec yihou-dsv41-gemmtune bash -c "[ -f /w/space_dsv41.py ] || { cp $A/$TU/space.py /w/space_orig.py; cp $A/$TU/space.py /w/space_dsv41.py; cat /w/space_dsv41.py.patch >> /w/space_dsv41.py; chmod a+rw /w/space_dsv41.py /w/space_orig.py; }"
docker ps -a --format '{{.Names}}' | grep -qx yihou-dsv41-gemmtune2 || docker run -d --name yihou-dsv41-gemmtune2 --network host --ipc host --ulimit core=0 \
  --device /dev/kfd --device /dev/dri --group-add video -e ROCR_VISIBLE_DEVICES=4,5,6,7 -e HOME=/w/home -e TMPDIR=/w/tmp \
  -v $W:/w -v $W/tri_w32x32:$A/$FAM -v $W/kernels.py:$A/$TU/kernels.py -v $W/space_dsv41.py:$A/$TU/space.py:ro --entrypoint sleep $IMAGE infinity
# timing probe: one M of wo_b on GPUs 4,5 (container ids 0,1); plan only first to see the candidate count
docker exec -w $A/$TU -e PYTHONPATH=$A yihou-dsv41-gemmtune2 bash -c "timeout 900 python3 sweep_configs.py gemm_afp8wfp8_a32_w32x32 --N 5120 --K 8192 --M 144 --gpu 0 1 --runs-dir /w/tri_runs/probe 2>&1 | tail -25"
