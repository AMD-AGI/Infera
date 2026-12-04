# tool3 A/B (GPUs 0-3): A = shipped Triton W32X32 tiles (container yihou-dsv41-inproc-nt), B = tuned copy mounted read-only
# (container yihou-dsv41-inproc-tuned). Interleaved A,B per point, then a second pass B,A. No profiler. Deletes nothing.
source /shared_nfs/yihou/dsv41_decode_kf/node/t3_env.sh
W=/mnt/m2m_nobackup/yihou/dsv41_decode_kf/gemm_tune; FAM=/sgl-workspace/aiter/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_a32_w32x32
cp /shared_nfs/yihou/dsv41_decode_kf/measure_src/scripts/run_grid_t3.sh $KIT_DIR/measure_scripts/
[ -d $W/tri_w32x32_final ] || cp -r $W/tri_w32x32 $W/tri_w32x32_final
(cd $W/tri_w32x32_final && sha256sum *.json) > $W/tri_w32x32_final.sha256
docker ps -a --format '{{.Names}}' | grep -qx yihou-dsv41-inproc-tuned || \
  CONTAINER=yihou-dsv41-inproc-tuned GPUS=0,1,2,3 EXTRA_MOUNTS="$EXTRA_MOUNTS $W/tri_w32x32_final:$FAM:ro" bash $KIT_DIR/sglang_inproc/tool3_spec_step/scripts/create_container.sh | tail -1
docker exec yihou-dsv41-inproc-tuned bash -c "cd $FAM && sha256sum GEMM-AFP8WFP8_A32_W32X32-N=5120-K=8192.json"; grep "N=5120-K=8192" $W/tri_w32x32_final.sha256
cd $B; for pass in 1 2; do for b in 8 16 32 40; do
  order="A B"; [ $pass = 2 ] && order="B A"
  for arm in $order; do c=yihou-dsv41-inproc-nt; [ $arm = B ] && c=yihou-dsv41-inproc-tuned
    PROF=0 CONTAINER=$c bash $KIT_DIR/measure_scripts/run_grid_t3.sh "$b" "131072" ab${arm}${pass}
  done; done; done
echo AB_DONE
