#!/bin/bash
# measure_node.sh: 60 s measurement of running yihou-gpuburn-g* containers on this host
echo "== $(hostname) $(date -u +%FT%TZ) nproc=$(nproc)"
declare -A P T1
for n in $(docker ps --format '{{.Names}}' --filter label=yihou-gpuburn=1 | sort); do
  P[$n]=$(docker inspect -f '{{.State.Pid}}' $n); T1[$n]=$(awk '{print $14+$15}' /proc/${P[$n]}/stat); done
amd-smi metric -g 0 --pcie 2>/dev/null | grep -E '^ *BANDWIDTH'
for i in $(seq 12); do rocm-smi --showuse | grep -oE 'GPU\[[0-9]\].*: [0-9]+' | awk -F': ' '{printf "%s ", $NF}'; echo; sleep 5; done | sort | uniq -c
for n in "${!P[@]}"; do t2=$(awk '{print $14+$15}' /proc/${P[$n]}/stat)
  echo "$n cpu%=$(awk -v a=${T1[$n]} -v b=$t2 -v h=$(getconf CLK_TCK) 'BEGIN{printf "%.1f",(b-a)/h/60*100}') $(grep -E 'RssAnon|RssFile' /proc/${P[$n]}/status | tr -s ' \t' ' ' | tr '\n' ' ')"; done | sort
amd-smi metric -g 0 --pcie 2>/dev/null | grep -E '^ *BANDWIDTH'
rocm-smi --showpower --showmeminfo vram 2>/dev/null | grep -E 'Power \(W\)|VRAM Total Used' | sed 's/\t\+/ /g'
uptime
