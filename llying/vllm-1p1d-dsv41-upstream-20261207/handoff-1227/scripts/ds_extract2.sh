#!/usr/bin/env bash
O=/mnt/m2m_nobackup/liyingli_dsv41/ds-swap
for p in "t4 infera-vllm-dsv41:20b31117e8d0-nc0e35334-m89994346-p95daf6e5" "ex infera-vllm-dsv41:265a27ab5f87-n44d15cc4-m44d15cc4-p44d1ff7c"; do
  set -- $p; [ -d $O/$1/flydsl ] || docker run --rm --entrypoint bash -v $O/$1:/out "$2" -c 'cd /usr/local/lib/python3.14/dist-packages && cp -a flydsl flydsl.libs flydsl-*.dist-info /out/ && chmod -R a+rX /out/flydsl*'
  ls -d $O/$1/flydsl*
done
