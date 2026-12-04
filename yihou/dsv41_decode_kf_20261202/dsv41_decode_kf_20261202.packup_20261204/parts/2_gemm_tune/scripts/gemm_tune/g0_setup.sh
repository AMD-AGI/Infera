#!/bin/bash
# Step-3 GEMM retune, setup on v3-200 (crusoe). Writable copies only; deletes nothing.
set -u
W=/mnt/m2m_nobackup/yihou/dsv41_decode_kf/gemm_tune; mkdir -p $W/home $W/tmp $W/tri_runs
IMAGE=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201
A=/sgl-workspace/aiter; FAM=aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_a32_w32x32; TU=aiter/ops/triton/utils/_triton/tuning
[ -d $W/prep ] || cp -r /shared_nfs/yihou/dsv41_decode_kf/gemm_tune_src/prep $W/prep
if [ ! -d $W/tri_w32x32_orig ]; then
  docker run --rm --entrypoint bash -v $W:/w $IMAGE -c "cp -r $A/$FAM /w/tri_w32x32_orig && cp -r $A/$FAM /w/tri_w32x32 && cp $A/$TU/kernels.py /w/kernels.py && cp $A/$TU/kernels.py /w/kernels_orig.py && ls $A/$TU"
  cat $W/prep/patches/tuning_kernels_w32x32.py.txt >> $W/kernels.py
  docker run --rm --entrypoint python3 -v $W:/w $IMAGE -I /w/prep/scripts/add_exact_m_bounds.py /w/tri_w32x32 /w/prep/tune_inputs/triton_w32x32_exact_m.json
fi
docker ps -a --format '{{.Names}}' | grep -qx yihou-dsv41-gemmtune || docker run -d --name yihou-dsv41-gemmtune --network host --ipc host --ulimit core=0 \
  --device /dev/kfd --device /dev/dri --group-add video -e ROCR_VISIBLE_DEVICES=0,1,2,3 -e HOME=/w/home -e TMPDIR=/w/tmp \
  -v $W:/w -v $W/tri_w32x32:$A/$FAM -v $W/kernels.py:$A/$TU/kernels.py --entrypoint sleep $IMAGE infinity
docker exec -w $A/$TU -e PYTHONPATH=$A yihou-dsv41-gemmtune bash -c 'python3 sweep_configs.py --help 2>&1 | head -40; ls; cat README* 2>/dev/null | head -80'
