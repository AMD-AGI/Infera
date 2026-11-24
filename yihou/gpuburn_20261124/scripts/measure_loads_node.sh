#!/bin/bash
# measure_loads_node.sh: runs ON a node with yihou-gpuburn-g* containers. 12x5 s busy/power samples (time-ordered),
# 3 docker-stats samples (cgroup CPU/mem; works under spur exec where container PIDs are not visible), VRAM, loads.
echo "== $(hostname) $(date -u +%FT%TZ)"
for n in $(docker ps --format '{{.Names}}' --filter label=yihou-gpuburn=1 | sort); do
  echo "$n $(docker inspect -f '{{.Config.Image}}' $n | sed 's|.*/||') $(docker logs $n 2>&1 | grep '^gpuburn:' | tail -1 | cut -d' ' -f5-)"; done
for s in $(seq 12); do rocm-smi --showuse --showpower 2>/dev/null | awk -F': ' '/GPU use/{u[substr($1,1,6)]=$NF} /Power \(W\)/{p[substr($1,1,6)]=$NF}
  END{printf "%s ", strftime("%T"); for(g=0;g<=7;g++){k="GPU["g"]"; printf "g%d=%s%%/%.0fW ", g, u[k], p[k]} print ""}'; sleep 5; done
for i in 1 2 3; do docker stats --no-stream --format '{{.Name}} cpu={{.CPUPerc}} mem={{.MemUsage}}' $(docker ps -q --filter label=yihou-gpuburn=1) | sort | tr '\n' ';'; echo; sleep 5; done
rocm-smi --showmeminfo vram 2>/dev/null | awk -F': ' '/Total Used/{printf "%s=%.1fGB ", substr($1,1,6), $NF/1e9} END{print ""}'
uptime
