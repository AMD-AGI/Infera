#!/usr/bin/env bash
# xferprobe / prof2 (desensitized merge of the two 2026-10-22 probes; run ON <prefill-node>, read-only):
# KV-transfer path probe during the scored (profiling) phase.
#  - rdmactr snapshots on both nodes at t0 and t1 (prof2 variant: every 30 s, 4 samples)
#  - N py-spy dumps of the prefill schedulers in between (prof2 variant: --native, every 5 s, N=12)
#  - per-thread CPU (top -H) of the prefill schedulers, 3 x 5 s
#  - (prof2) 3 py-spy dumps of the decode schedulers
# Usage: xferprobe.sh <round> <label> [SPAN=120] [N=5]
# Read: count, per scheduler, which threads are active across the dumps (one busy transfer_worker among idle peers
# = degenerate queue shard; workers spinning in getBatchTransferStatus = waiting on the wire/sync, not working).
set -uo pipefail
RD=$1; LB=$2; SPAN=${3:-120}; N=${4:-5}
O=${WORK:?}/probe.$RD.$LB; mkdir -p "$O"
C=${CTR:?}-prefill-0; CD=${CTR}-decode-0
ctr(){ bash "$WORK/rdmactr.sh" "$1" >> "$O/rdma.P.log"; ssh -o BatchMode=yes "${DECODE_NODE:?}" bash "$WORK/rdmactr.sh" "$1" >> "$O/rdma.D.log"; }
ctr t0
docker exec "$C" bash -c 'top -H -b -n 3 -d 5 -p $(ps -eo pid,comm | awk "/sglang::schedul/{print \$1}" | paste -sd,)' > "$O/topH.txt" 2>&1 &
for i in $(seq 1 "$N"); do
  docker exec "$C" bash -c 'for p in $(ps -eo pid,comm | awk "/sglang::schedul/{print \$1}"); do echo "===== pid $p"; py-spy dump --native --pid $p 2>&1; done' > "$O/pyspy.$i.$(date -u +%H%M%S).txt" 2>&1
  sleep $(( SPAN / N ))
done
for i in 1 2 3; do
  ssh -o BatchMode=yes "$DECODE_NODE" "docker exec $CD bash -c 'for p in \$(ps -eo pid,comm | awk \"/sglang::schedul/{print \\\$1}\"); do echo \"===== pid \$p\"; py-spy dump --pid \$p 2>&1; done'" > "$O/dec.pyspy.$i.txt" 2>&1
  sleep 5
done
wait
ctr t1
echo "$(date -u +%FT%TZ) done" >> "$O/done.txt"
