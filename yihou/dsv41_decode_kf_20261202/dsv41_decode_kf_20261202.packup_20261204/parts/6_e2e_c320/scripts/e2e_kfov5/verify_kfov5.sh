#!/bin/bash
# verify_kfov5.sh <run tag T> : per engine container, which processes have the overlay5 topk .so mapped (= overlay5 activated
# in that process: _ov_topk loads it at activation) and which load /kfov5 python files; D must show it in every scheduler rank,
# P in none. Read-only (docker exec reads /proc inside each container).
T=${1:?tag}
for r in p0 p1 d0; do
  c=yihou-dsv41-$T-$r
  docker exec $c bash -c '
    n=0; k=0; for p in /proc/[0-9]*; do
      cm=$(tr "\0" " " < $p/cmdline 2>/dev/null | cut -c1-60); case "$cm" in *python*|*sglang*) ;; *) continue;; esac
      cn=$(cat $p/comm 2>/dev/null); n=$((n+1))
      if grep -q module_moe_topk_kfmain $p/maps 2>/dev/null; then k=$((k+1)); echo "  KFOV5 pid=${p#/proc/} comm=$cn"; fi
    done; echo "  python procs=$n kfov5_loaded=$k; pth=$(ls /opt/venv/lib/python3.12/site-packages/zz_kfov5.pth 2>/dev/null || echo none)"' 2>&1 | sed "s/^/$r /"
done
