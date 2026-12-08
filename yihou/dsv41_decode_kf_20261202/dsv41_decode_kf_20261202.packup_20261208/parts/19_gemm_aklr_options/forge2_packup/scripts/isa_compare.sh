#!/usr/bin/env bash
# Compare the two offline gfx950 builds (B_SHUF 0 vs 1) per M: load opcodes, VGPRs, occupancy, opcode-stream diff.
# usage: bash isa_compare.sh <dir with n*_shuf{0,1}.amdgcn> [M ...]   (default M: 6 156). Writes ops_m*_s*.txt there.
set -euo pipefail
cd "$1"; shift; MS=${*:-6 156}
for m in $MS; do
  for s in 0 1; do
    f=n1792_k5120_m${m}__ring_kernel_shuf$s.amdgcn
    echo "== M$m B_SHUF=$s"
    grep -oE "^\s*(global_load|buffer_load)[a-z0-9_]*" "$f" | sort | uniq -c
    grep -E "; (NumVgprs|Occupancy|ScratchSize):" "$f"
    grep -E "^\s+[a-z_][a-z0-9_]* " "$f" | awk '{print $1}' > ops_m${m}_s$s.txt
  done
  echo "== M$m opcode diff (< B_SHUF=0, > B_SHUF=1)"
  diff ops_m${m}_s0.txt ops_m${m}_s1.txt | grep -E "^[<>]" | sort | uniq -c | sort -rn | head -12 || true
done
