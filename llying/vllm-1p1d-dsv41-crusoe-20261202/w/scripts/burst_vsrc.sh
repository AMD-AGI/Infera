#!/usr/bin/env bash
# Burst job (12-08): copy vllm + aiter python packages out of image 8a13616 to NFS (read-only source for the k61 feasibility check).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/scripts/env.sh
IMAGE=infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616
IMAGE_TAR=/shared_nfs/liyingli/images/infera-vllm-dsv41_054985cc1e03-dsv41f-8a13616.tar
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "-- loading $IMAGE_TAR"; timeout 1800 docker load -i "$IMAGE_TAR" 2>&1 | tail -3; }
D=/shared_nfs/liyingli/vllm-pd-dpsk/src/img-8a13616; mkdir -p $D
docker run --rm --entrypoint bash -v $D:/out "$IMAGE" -c 'cd /usr/local/lib/python3.14/dist-packages && tar --exclude="*.so" --exclude="__pycache__" -cf - vllm aiter | tar -xf - -C /out' 
echo "$(ts) vsrc rc=$? $(du -sh $D | cut -f1)" | tee -a $W/logs/summary.log
