#!/usr/bin/env bash
# node_probe1s - read-only 1-s node probe (handoff:tools node node-probes).
# Purpose : 1-s samples of per-NIC RDMA hw counters (tx/rx RDMA unicast bytes, retransmitted packets, ACK timeouts)
#           -> <out>.<host>.rdma1s; per-core CPU busy % over the whole window -> <out>.<host>.cpu; rocm-smi use/power
#           every 10 s -> <out>.<host>.gpu; threads above 30 % CPU from `top -H` -> <out>.<host>.topH.
#           Writes <out>.<host>.done when finished.
# Inputs  : argv[1] = output prefix, argv[2] = seconds (default 120). Env: RDMA_DEVS = space-separated RDMA device
#           names (default ionic_0 .. ionic_7, the ionic-driver NICs of the source cluster; change for your NICs -
#           the counter file names under /sys/class/infiniband/<dev>/ports/1/hw_counters are vendor specific).
#           Run ON the node to probe.
# Outputs : <out>.<host>.{rdma1s,cpu,gpu,topH,done}.
# Origin  : pack-up llrepro-c96-bottleneck (2026-10-26), scripts/node_probe1s (written 10-24). Desensitized: the
#           device list became ${RDMA_DEVS} with the original list as default; logic unchanged.
# usage   : bash node_probe1s.sh <outprefix> [seconds]
o=$1; s=${2:-120}; h=$(hostname -s)
RDMA_DEVS=${RDMA_DEVS:-"ionic_0 ionic_1 ionic_2 ionic_3 ionic_4 ionic_5 ionic_6 ionic_7"}
cpu(){ awk '/^cpu[0-9]/{print $1, $2+$3+$4+$7+$8, $2+$3+$4+$5+$6+$7+$8}' /proc/stat; }
c0=$(cpu)
( for i in $(seq 1 $((s/10))); do echo "== $(date -u +%T)"; rocm-smi --showuse --showpower --json 2>/dev/null; echo; sleep 10; done ) > $o.$h.gpu &
for i in $(seq 1 $s); do
  t=$(date -u +%s.%N)
  for d in $RDMA_DEVS; do
    p=/sys/class/infiniband/$d/ports/1/hw_counters
    echo "$t $d $(cat $p/tx_rdma_ucast_bytes $p/rx_rdma_ucast_bytes $p/tx_rdma_retx_pkts $p/tx_rdma_ack_timeout 2>/dev/null | tr '\n' ' ')"
  done
  sleep 1
done > $o.$h.rdma1s
c1=$(cpu)
join <(echo "$c0") <(echo "$c1") | awk '{b=($4-$2)/(($5-$3)+1e-9)*100; print $1, b}' > $o.$h.cpu
top -H -b -n 2 -d 5 | awk '/^top -/{k++} k==2 && $9+0>30 {print $1, $9, $12}' | head -40 > $o.$h.topH
wait; echo done > $o.$h.done
