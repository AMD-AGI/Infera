#!/bin/bash
# probe_run.sh <img> <PROBE> [docker -e args...] -> prints cpu% of the container's process over 10 s
img=$1; m=$2; shift 2; D=/var/tmp/yihou/gpuburn_20261124; G=${G:-7}
docker run -d --rm --name yihou-gpuburn-p$G --network none --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=$G -e PROBE=$m "$@" -v $D:/burn:ro --entrypoint python3 $img /burn/probe.py >/dev/null
sleep 22; P=$(docker inspect -f '{{.State.Pid}}' yihou-gpuburn-p$G) || exit 1
t1=$(awk '{print $14+$15}' /proc/$P/stat); sleep 10; t2=$(awk '{print $14+$15}' /proc/$P/stat)
echo "$img | $m $* | cpu%=$(( (t2-t1)/10 )) | rss=$(awk '/VmRSS/{printf "%d MB",$2/1024}' /proc/$P/status)"
docker stop yihou-gpuburn-p$G >/dev/null; while docker inspect yihou-gpuburn-p$G >/dev/null 2>&1; do sleep 1; done
