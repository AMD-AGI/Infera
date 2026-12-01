#!/bin/bash
# After go_r17rsvchk.sh (and go_r16p3.sh) exit and no yihou-dsv41-* container remains, run p3_vs_opus_v2.py on GPU 0.
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119; L=/mnt/m2m_nobackup/yihou/dsv41_sgl/p3bench; R=$N/runs/p3_vs_opus_v3059r16
IMG=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111
while ps -eo args | grep -q "[g]o_r17rsvchk.sh\|[g]o_r16p3.sh"; do sleep 20; done
for i in $(seq 1 40); do docker ps --format '{{.Names}}' | grep -q '^yihou-dsv41-' || break; sleep 15; done
echo "$(date -u +%FT%TZ) p3v2 start"
docker run --rm --name yihou-dsv41-p3check2 --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
  -e HIP_VISIBLE_DEVICES=0 -e HOME=/lhome -e TRITON_CACHE_DIR=/ltriton -v $L/home:/lhome -v $L/triton:/ltriton \
  -v $N/overlays/p3_fp8:/o:ro -v $R:/out --entrypoint python3 $IMG /o/p3_vs_opus_v2.py --out /out/p3_vs_opus_v2.json > $R/p3_vs_opus_v2.log 2>&1
echo "$(date -u +%FT%TZ) p3v2 rc=$?"
