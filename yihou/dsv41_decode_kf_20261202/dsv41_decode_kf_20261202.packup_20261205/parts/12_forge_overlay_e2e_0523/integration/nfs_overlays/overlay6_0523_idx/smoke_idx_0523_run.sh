#!/bin/bash
# GPU gate for the 0.5.23 indexer arms, ON the node host, before any e2e (forge2 12-05). Runs one-off containers of the
# AKLR image on ONE free GPU with the arm's mounts from a NODE-LOCAL copy of the arm dir:
#   OVL=<node-local copy of overlay6_0523_idx> IMG=<AKLR image> GPU=<g> OUT=<yihou log dir> bash smoke_idx_0523_run.sh
#   a) topk build (build_topk_0523.sh -> $OVL/topk)        b) smoke_kfov5.py (mhc/gemm SNR, sites, topk .so) on 0.5.23
#   c) smoke_idx_0523.py (flydsl 0.4.2, kf10 compile + top-k == torch.topk, activation with indexer, indexer JIT builds;
#      skipped in the 4-op dir)  d) smoke_topk_path_0523.py: topk through sglang biased_topk_jit_kernel_impl
# Pass = "TOPK_0523_OK" and "FAILS: none" in b, c, d; the script exits 0 only then (GATE_PASS / GATE_FAIL line). SPUR_JOB_ID set ->
# containers get --label spur_job_id=<id> like the chain's. Deletes nothing.
set -uo pipefail
: "${OVL:?}"; : "${IMG:?}"; : "${OUT:?}"; GPU=${GPU:-7}
case "$OVL$OUT" in *yihou*yihou*) ;; *) echo "OVL and OUT must be yihou paths" >&2; exit 2;; esac
mkdir -p "$OUT"
M=(-v "$OVL/ab_overlay6:/kfov6:ro" -v "$OVL/topk:/kfov5_topk:ro"
   -v "$OVL/zz_kfov6_0523.pth:/opt/venv/lib/python3.12/site-packages/zz_kfov6_0523.pth:ro")
[ -d "$OVL/flydsl042" ] && M+=(-v "$OVL/flydsl042:/kfov6_flydsl:ro")   # idx dirs only (the 4-op dir runs the image flydsl)
R=(docker run --rm --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined ${SPUR_JOB_ID:+--label spur_job_id=$SPUR_JOB_ID})
"${R[@]}" --name "yihou-dsv41-idxsmk-topk-$$" -v "$OVL:/ovl" --entrypoint bash -e SMOKE_GPU="$GPU" "$IMG" /ovl/build_topk_0523.sh /ovl/topk \
  > "$OUT/a_topk_build.log" 2>&1; tail -1 "$OUT/a_topk_build.log"
"${R[@]}" --name "yihou-dsv41-idxsmk-b-$$" "${M[@]}" -w /sgl-workspace -e HIP_VISIBLE_DEVICES="$GPU" -e KFOV_COMPAT=0523 \
  -e KFOV_OPS=moe,indexer,smla,mhc,gemm,topk -e KFOV_REPORT=/tmp/kfov_b --entrypoint bash "$IMG" -c \
  "KFOV_OPS=smla,mhc,gemm,topk python3 /kfov6/smoke_kfov5.py" > "$OUT/b_smoke_kfov5.log" 2>&1; grep "FAILS:" "$OUT/b_smoke_kfov5.log"
# (d) 12-05: topk through sglang's own caller (biased_topk_jit_kernel_impl), covered + pass-through calls
"${R[@]}" --name "yihou-dsv41-idxsmk-d-$$" "${M[@]}" -w /sgl-workspace -e HIP_VISIBLE_DEVICES="$GPU" -e SGLANG_USE_AITER=1 \
  -e KFOV_OPS=topk -e KFOV_COMPAT=0523 -e KFOV_REPORT=/tmp/kfov_d --entrypoint bash "$IMG" -c \
  "python3 /kfov6/smoke_topk_path_0523.py" > "$OUT/d_smoke_topk_path.log" 2>&1; grep -E "^(PASS|FAIL)|FAILS:" "$OUT/d_smoke_topk_path.log"
[ -f "$OVL/ab_overlay6/smoke_idx_0523.py" ] || { echo "(c) skipped: no indexer smoke in this dir" > "$OUT/c_smoke_idx.log"; echo "FAILS: none" >> "$OUT/c_smoke_idx.log"; }
[ -f "$OVL/ab_overlay6/smoke_idx_0523.py" ] && "${R[@]}" --name "yihou-dsv41-idxsmk-c-$$" "${M[@]}" -w /sgl-workspace -e HIP_VISIBLE_DEVICES="$GPU" --entrypoint bash "$IMG" -c \
  "python3 /kfov6/smoke_idx_0523.py" > "$OUT/c_smoke_idx.log" 2>&1; grep -E "^(PASS|FAIL)|FAILS:" "$OUT/c_smoke_idx.log"
ok=1
grep -q TOPK_0523_OK "$OUT/a_topk_build.log" || ok=0
grep -q "FAILS: none" "$OUT/b_smoke_kfov5.log" || ok=0
grep -q "FAILS: none" "$OUT/c_smoke_idx.log" || ok=0
grep -q "FAILS: none" "$OUT/d_smoke_topk_path.log" || ok=0
if [ "$ok" = 1 ]; then echo GATE_PASS; exit 0; else echo GATE_FAIL; exit 1; fi
