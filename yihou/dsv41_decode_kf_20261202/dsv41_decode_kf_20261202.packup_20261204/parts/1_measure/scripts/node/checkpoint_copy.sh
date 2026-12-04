#!/bin/bash
# Checkpoint: copy node-local results to crusoe NFS /shared_nfs/yihou/dsv41_decode_kf/node_v3200_final/. Copies only; deletes nothing.
L=/mnt/m2m_nobackup/yihou/dsv41_decode_kf; N=/shared_nfs/yihou/dsv41_decode_kf/node_v3200_final; mkdir -p $N/t2 $N/calib_traces $N/gemm_tune
for d in $L/work/iterations/t2wsc*_l4k $L/work/iterations/t2m4_l4k; do n=$(basename $d); mkdir -p $N/t2/$n; cp $d/*.md $d/launch_status.json $d/command.json $N/t2/$n/ 2>/dev/null; done
for d in $L/work/iterations/t2x_l4k $L/work/iterations/t2xr*_l4k; do n=$(basename $d); mkdir -p $N/t2/$n; cp -r $d/aklr_export $d/launch_status.json $N/t2/$n/ 2>/dev/null; done
cp -r $L/work/cap_l4k $N/t2/ 2>/dev/null
T=/mnt/m2m_nobackup/yihou/dsv41_sgl/s16-v200c2-2p1d4-stickyp2-mr1024-m085d084/d0/tmp/calib
for p in 31326 31327 31328 31329; do cp $T/trace-$p.json $T/steps-$p.json $T/calib-$p.log $N/calib_traces/ 2>/dev/null; done
(cd $N/calib_traces && sha256sum trace-*.json > traces.sha256)
cp -r $L/gemm_tune/tri_w32x32_final $L/gemm_tune/tri_w32x32_orig $L/gemm_tune/before $N/gemm_tune/ 2>/dev/null
cp $L/gemm_tune/*.log $L/gemm_tune/*.sh $L/gemm_tune/space_dsv41.py $L/gemm_tune/kernels.py $N/gemm_tune/ 2>/dev/null
mkdir -p $N/gemm_tune/final_rounds; find $L/gemm_tune/tri_runs -name "*.final.jsonl" -exec cp {} $N/gemm_tune/final_rounds/ \; 2>/dev/null
cp -r $L/logs $N/node_logs 2>/dev/null
du -sh $N; ls $N $N/t2 | head -40
