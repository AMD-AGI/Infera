W=/mnt/m2m_nobackup/yihou/dsv41_decode_kf/gemm_tune; A=/sgl-workspace/aiter; TU=aiter/ops/triton/utils/_triton/tuning
docker exec yihou-dsv41-gemmtune bash -c "grep -q gemm_afp8wfp8_a32_w32x32 /w/kernels.py || cat /w/prep/patches/tuning_kernels_w32x32.py.txt >> /w/kernels.py; chmod -R a+rwX /w/tri_w32x32 /w/tri_w32x32_orig /w/kernels.py /w/kernels_orig.py; python3 -I /w/prep/scripts/add_exact_m_bounds.py /w/tri_w32x32 /w/prep/tune_inputs/triton_w32x32_exact_m.json"
docker exec -w $A/$TU -e PYTHONPATH=$A yihou-dsv41-gemmtune bash -c 'python3 sweep_configs.py --help | grep -A3 "^  kernel" ; python3 - <<EOP
import space, json
print({k:v for k,v in space.SEARCH_SPACE.items()})
EOP
cat /sgl-workspace/aiter/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_a32_w32x32/GEMM-AFP8WFP8_A32_W32X32-N=1792-K=5120.json | head -40; ls /sgl-workspace/aiter/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_a32_w32x32/'
