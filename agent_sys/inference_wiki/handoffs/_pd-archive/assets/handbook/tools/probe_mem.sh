#!/usr/bin/env bash
# probe_mem - read-only memory / CPU sampler for one node during a run (handoff:tools node node-probes).
# Purpose : every 10 s: rocm-smi VRAM used/total + GPU use % + power (JSON) -> <out>.<host>.vram; docker stats of our
#           ${CTR}* containers (CPU %, host memory) + `free -g` -> <out>.<host>.dstats; in parallel the 1-s RDMA/CPU probe
#           (node_probe1s.sh, expected next to this script). Writes <out>.<host>.memdone when finished.
# Inputs  : argv[1] = output prefix (e.g. ${RUN_DIR}/probe/p1), argv[2] = seconds (default 180). Env: CTR (default pd-llr).
#           Run ON the node to probe.
# Outputs : <out>.<host>.{vram,dstats,memdone} plus node_probe1s outputs.
# Origin  : pack-up llrepro-c96-bottleneck (2026-10-26), probe_mem. Desensitized: the probe path now resolves next to
#           this file, container filter -> ${CTR}; logic unchanged.
# usage   : bash probe_mem.sh <outprefix> [seconds]
o=$1; s=${2:-180}; h=$(hostname -s); D=$(cd "$(dirname "$0")" && pwd); CTR=${CTR:-pd-llr}
bash $D/node_probe1s.sh $o $s &
for i in $(seq 1 $((s/10))); do
  echo "== $(date -u +%T)" >> $o.$h.vram
  rocm-smi --showmeminfo vram --showuse --showpower --json 2>/dev/null >> $o.$h.vram; echo >> $o.$h.vram
  echo "== $(date -u +%T)" >> $o.$h.dstats
  docker stats --no-stream --format '{{.Name}} cpu={{.CPUPerc}} mem={{.MemUsage}}' 2>/dev/null | grep "$CTR" >> $o.$h.dstats
  free -g | head -2 >> $o.$h.dstats
  sleep 10
done
wait; echo done > $o.$h.memdone
