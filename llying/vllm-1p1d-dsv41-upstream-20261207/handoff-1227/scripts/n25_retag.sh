#!/usr/bin/env bash
# n25_retag.sh (12-25): points arms/n25.sh and the queue/N25 entries not yet run at the image kit-n1225's HEAD builds.
set -eu; cd /shared_nfs/liyingli/vllm-pd-dpsk/w-up; K=../kit-n1225/examples/vllm_1p1d_dsv41_flash
c=$(git -C ../kit-n1225 rev-parse --short=12 HEAD); h=$(sed 's/#.*//' $K/vllm-prs.txt | awk 'NF {$1=$1; print}' | sha1sum | cut -c1-8)
v=$(sed -nE 's/^VLLM_COMMIT="\$\{VLLM_COMMIT:-([0-9a-f]{8}).*/\1/p' $K/build_image.sh); IMG=infera-vllm-dsv41:$c-n$v-m$v-p$h
sed -i -E "s#infera-vllm-dsv41:[0-9a-f]{12}-n[0-9a-f]{8}-m[0-9a-f]{8}-p[0-9a-f]{8}#$IMG#; s#kit-n1225 [0-9a-f]{12}#kit-n1225 $c#" arms/n25.sh queue/N25/*.sh
grep -h "infera-vllm" arms/n25.sh queue/N25/*.sh | cut -c1-140; echo "$IMG"
