#!/bin/bash
# load_matrix.sh <image> : start the 5 loads on GPUs 3..7 of THIS host via the skill, measure 60 s, stop.
IMG=$1; G=$(dirname "$0")/../skill/gpu-burn/scripts/gpuburn.sh
LOADS=(gemm_bf16 gemm_fp64 hbm_stream attention gather_scatter); GPUS=(3 4 5 6 7)
echo "== $(hostname) $(date -u +%FT%TZ) image=$IMG"
for i in 0 1 2 3 4; do BURN_LOAD=${LOADS[$i]} bash $G local start ${GPUS[$i]} $IMG | grep -E 'gpuburn:|FAIL|no start'; done
sleep 10
declare -A P T1
for g in "${GPUS[@]}"; do P[$g]=$(docker inspect -f '{{.State.Pid}}' yihou-gpuburn-g$g 2>/dev/null) || continue; T1[$g]=$(awk '{print $14+$15}' /proc/${P[$g]}/stat); done
for s in $(seq 12); do rocm-smi --showuse --showpower | awk -F': ' '/GPU use/{u[substr($1,1,6)]=$NF} /Power \(W\)/{p[substr($1,1,6)]=$NF} END{printf "%s ", strftime("%T"); for(g=3;g<=7;g++){k="GPU["g"]"; printf "g%d=%s%%/%sW ", g, u[k], p[k]} print ""}'; sleep 5; done | nl -w2
for g in "${GPUS[@]}"; do [ -n "${P[$g]:-}" ] || { echo "g$g: NOT RUNNING: $(docker logs yihou-gpuburn-g$g 2>&1 | tail -2)"; continue; }
  t2=$(awk '{print $14+$15}' /proc/${P[$g]}/stat)
  echo "g$g $(docker logs yihou-gpuburn-g$g 2>&1 | grep '^gpuburn:' | cut -d' ' -f5-) cpu%=$(awk -v a=${T1[$g]} -v b=$t2 'BEGIN{printf "%.1f",(b-a)/100/60*100}') rss=$(awk '/VmRSS/{printf "%dMB",$2/1024}' /proc/${P[$g]}/status) vram=$(rocm-smi -d $g --showmeminfo vram | awk -F': ' '/Total Used/{printf "%.1fGB",$NF/1e9}')"; done
bash $G local stop 3,4,5,6,7 >/dev/null
