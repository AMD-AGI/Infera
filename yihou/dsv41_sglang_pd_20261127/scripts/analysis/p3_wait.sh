#!/bin/bash
# After go_r15p0.sh exits and no yihou-dsv41-* container remains, run p3_opbench.py on GPU 0 (node-local caches), then a
# second shape with 32 heads. Results to $N/runs/p3_opbench_<node>/.
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; NODE=${1:?node}; L=/mnt/m2m_nobackup/yihou/dsv41_sgl/p3bench
IMG=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111; R=$N/runs/p3_opbench_$NODE; mkdir -p "$R" "$L/triton" "$L/home"
while ps -eo args | grep -q "[g]o_r15p0.sh"; do sleep 30; done
for i in $(seq 1 60); do docker ps --format '{{.Names}}' | grep -q '^yihou-dsv41-' || break; sleep 15; done
echo "$(date -u +%FT%TZ) p3 bench start"
for H in 64 32; do
  docker run --rm --name yihou-dsv41-p3bench --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
    -e HIP_VISIBLE_DEVICES=0 -e HOME=/lhome -e TRITON_CACHE_DIR=/ltriton -v $L/home:/lhome -v $L/triton:/ltriton \
    -v $N/analysis:/a:ro -v $R:/out --entrypoint python3 $IMG /a/p3_opbench.py --heads $H --out /out/p3_h$H.json > $R/p3_h$H.log 2>&1
  echo "$(date -u +%FT%TZ) p3 H=$H rc=$?"
done
