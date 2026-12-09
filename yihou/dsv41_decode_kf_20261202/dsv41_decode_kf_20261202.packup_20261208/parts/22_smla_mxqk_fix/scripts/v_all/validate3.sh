#!/usr/bin/env bash
# In the loop container: aklr validate --validators audit,bench of the 2 dsv4_sparse_decode schemas in 3 AKLR trees
# (PR #512 061ebd0e3 = MX on as shipped; F1 = MX off; mxfix = MX on with the EXACT fix), one after another on the
# container's GPU. Each tree is unpacked to a NEW dir under /out and made a git repo (validate needs one). Deletes nothing.
set -uo pipefail
export AKLR_KERNEL_CACHE_DIR=/cache/aklr-kernels XDG_CACHE_HOME=/cache/xdg
for t in pr_061ebd0e3 f1 mxfix; do
  d=/out/vtree3_$t
  [ -e "$d" ] && { echo "$d exists"; continue; }
  mkdir -p "$d" && tar -xzf "/cand/v_all/aklr_$t.tgz" -C "$d"
  (cd "$d" && git init -q && git -c user.name=yihou -c user.email=yihou@amd.com add -A \
     && git -c user.name=yihou -c user.email=yihou@amd.com commit -q -m "tree $t")
  (cd "$d" && PYTHONPATH=$d python3 -m aklr validate --validators audit,bench --devices 0 --out "/out/validate3_$t" \
     aklr/plugins/sglang/layers/sparse_mla/impls/triton/dsv4_sparse_decode_*/*.json) > "/out/validate3_$t.log" 2>&1
  echo "$t rc=$?" >> /out/validate3.rc
done
echo ALL_DONE >> /out/validate3.rc
