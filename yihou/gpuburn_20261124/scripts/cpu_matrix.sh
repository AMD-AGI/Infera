#!/bin/bash
# usage: cpu_matrix.sh <label> [-e K=V ...]  -> runs burner on GPU7 40s, prints busy samples + process CPU% over 20s
L=$1; shift
D=/var/tmp/yihou/gpuburn_20261124; IMG=${IMG:-vllm/vllm-openai-rocm:v0.29.0}; G=${G:-7}
docker run -d --rm --name yihou-gpuburn-t$G --network none --device /dev/kfd --device /dev/dri --group-add video \
  --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=$G "$@" -v $D:/burn:ro --entrypoint python3 $IMG /burn/gpuburn.py >/dev/null
sleep 25
P=$(docker inspect -f "{{.State.Pid}}" yihou-gpuburn-t$G) || exit 1; t1=$(awk '{print $14+$15}' /proc/$P/stat)
B=$(for i in 1 2 3 4; do rocm-smi -d $G --showuse | grep -o 'use (%): [0-9]*' | awk '{print $3}'; sleep 5; done | tr '\n' ' ')
t2=$(awk '{print $14+$15}' /proc/$P/stat)
echo "$L | busy: $B| cpu%=$(( (t2-t1) * 100 / 100 / 20 )) | rss=$(awk '/VmRSS/{print $2/1024 " MB"}' /proc/$P/status) | $(docker logs yihou-gpuburn-t$G 2>&1 | grep gpuburn: | tail -1)"
docker stop yihou-gpuburn-t$G >/dev/null; while docker inspect yihou-gpuburn-t$G >/dev/null 2>&1; do sleep 1; done
