#!/usr/bin/env bash
# Copies aiter and amd_kernels out of the two dsweep images to node-local storage, for component swaps (12-25).
set -uo pipefail
O=/mnt/m2m_nobackup/liyingli_dsv41/ds-swap; mkdir -p $O
x() {  # x TAG IMG
  local d=$O/$1; [ -f $d/DONE ] && { echo "$1 present"; return; }
  rm -rf $d; mkdir -p $d
  docker run --rm --entrypoint bash -v $d:/out "$2" -c 'cd /usr/local/lib/python3.14/dist-packages && ls -d aiter amd_aiter* amd_kernels* triton* flydsl* 2>/dev/null; du -sh aiter amd_kernels 2>/dev/null; pip show amd-aiter amd-kernels flydsl triton torch 2>/dev/null | grep -E "^(Name|Version)"; cp -a aiter amd_kernels /out/ && for f in amd_aiter*.dist-info amd_kernels*.dist-info; do cp -a $f /out/; done; chmod -R a+rX /out' && touch $d/DONE
}
x t4 infera-vllm-dsv41:20b31117e8d0-nc0e35334-m89994346-p95daf6e5
x ex infera-vllm-dsv41:265a27ab5f87-n44d15cc4-m44d15cc4-p44d1ff7c
du -sh $O/*; ls $O/t4 $O/ex
