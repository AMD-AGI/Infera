R=/mnt/m2m_nobackup/yihou/dsv41_decode_kf
cp /shared_nfs/yihou/dsv41_decode_kf/node/yihou_acttest.py $R/e2e_kfov5/acttest.py
timeout 600 docker run --rm --name yihou-dsv41-acttest -v $R/kit_t3/ab_overlay5:/kfov5:ro -v $R/cache_t3/aiter_topk_main/jit:/kfov5_topk:ro \
  -v $R/e2e_kfov5/zz_kfov5.pth:/opt/venv/lib/python3.12/site-packages/zz_kfov5.pth:ro -v $R/e2e_kfov5:/t:ro \
  --entrypoint bash lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201 -c 'cd /tmp && python3 /t/acttest.py 2>&1 | grep -v "^\[aiter\]" | tail -25'
