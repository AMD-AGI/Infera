#!/usr/bin/env bash
# Copies aiter and amd_kernels out of the two dsweep images to node-local storage, for component swaps (12-25).
set -uo pipefail
O=/mnt/m2m_nobackup/liyingli_dsv41/ds-swap; mkdir -p $O
x() {  # x TAG IMG
  local d=$O/$1 t=/shared_nfs/liyingli/images/${2//[:\/]/_}.tar; [ -f $d/DONE2 ] && { echo "$1 present"; return; }
  docker image inspect "$2" > /dev/null 2>&1 || docker load -i $t > /dev/null
  rm -rf $d; mkdir -p $d
  docker run --rm --entrypoint bash -v $d:/out "$2" -c 'cd /usr/local/lib/python3.14/dist-packages && cp -a aiter amd_kernels flydsl flydsl.libs /out/ && chmod -R a+rX /out' && touch $d/DONE2
}
x t4 infera-vllm-dsv41:20b31117e8d0-nc0e35334-m89994346-p95daf6e5
ls $O/t4
