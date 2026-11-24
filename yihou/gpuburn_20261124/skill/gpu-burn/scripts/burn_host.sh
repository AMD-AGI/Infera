#!/bin/bash
# burn_host.sh — runs ON the target host. start|stop|status for GPU burn containers.
#   burn_host.sh start  <gpus|all> [image]
#   burn_host.sh stop   <gpus|all>
#   burn_host.sh status
#   burn_host.sh build             build the slim image yihou-gpuburn:rocm7.14 (~4.3 GB, needs internet)
# One container per GPU: yihou-gpuburn-g<idx>. The burner (gpuburn.py) is embedded below as
# base64 (__GPUBURN_B64__ is filled in by gpuburn.sh) and passed via env, so no bind mount is needed.
# Env: BURN_LOAD, BURN_N, BURN_BURST_MS, BURN_POLL_S passed through to the container if set.
set -u
ACT=${1:-status}; GPUS=${2:-}; IMG=${3:-${GPUBURN_IMAGE:-}}
PREFIX=yihou-gpuburn-g
B64='__GPUBURN_B64__'

die() { echo "ERROR: $*" >&2; exit 1; }
docker ps >/dev/null 2>&1 || die "docker not usable by $(id -un) on $(hostname)"
ngpu() { ls -d /sys/class/kfd/kfd/topology/nodes/*/ 2>/dev/null | while read -r n; do
           [ "$(cat "$n/properties" 2>/dev/null | awk '/simd_count/{print $2}')" != "0" ] && echo x; done | wc -l; }
expand() { if [ "$1" = all ]; then seq 0 $(( $(ngpu) - 1 )); else echo "$1" | tr ',' '\n'; fi; }

pick_image() {   # newest local image whose python3 imports torch; preferred: our slim image
  local c
  for c in $(docker images --format '{{.Repository}}:{{.Tag}}' | grep -E \
      '^yihou-gpuburn:|^rocm/atom|^lmsysorg/sglang|^rocm/sgl-dev|^rocm/vllm|^vllm/vllm-openai-rocm|^rocm/pytorch|^rocm/primus' | grep -v '<none>'); do
    if timeout 120 docker run --rm --network none --entrypoint python3 "$c" -c 'import torch' >/dev/null 2>&1; then
      echo "$c"; return 0; fi
  done
  return 1
}

case "$ACT" in
start)
  [ -n "$GPUS" ] || die "usage: start <gpus|all> [image]"
  [ -n "$IMG" ] || IMG=$(pick_image) || die "no local image with torch; pass one or build yihou-gpuburn (Dockerfile)"
  echo "host=$(hostname) image=$IMG"
  for g in $(expand "$GPUS"); do
    if docker ps -q --filter "name=^${PREFIX}${g}$" | grep -q .; then echo "g$g: already burning"; continue; fi
    docker run -d --rm --name "${PREFIX}${g}" --label yihou-gpuburn=1 --network none \
      --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined \
      --cpus 1 --memory 4g --stop-timeout 15 \
      -e HIP_VISIBLE_DEVICES="$g" -e GPUBURN_B64="$B64" \
      ${BURN_LOAD:+-e BURN_LOAD=$BURN_LOAD} ${BURN_N:+-e BURN_N=$BURN_N} ${BURN_BURST_MS:+-e BURN_BURST_MS=$BURN_BURST_MS} ${BURN_POLL_S:+-e BURN_POLL_S=$BURN_POLL_S} \
      --entrypoint python3 "$IMG" -c 'import base64,os;exec(compile(base64.b64decode(os.environ["GPUBURN_B64"]),"gpuburn.py","exec"))' \
      >/dev/null && echo "g$g: started" || echo "g$g: FAILED to start"
  done
  # confirm each burner reached its loop (prints "gpuburn: ..." after calibration)
  for g in $(expand "$GPUS"); do
    for _ in $(seq 60); do docker logs "${PREFIX}${g}" 2>&1 | grep -q '^gpuburn:' && break; sleep 2; done
    echo "g$g: $(docker logs "${PREFIX}${g}" 2>&1 | grep '^gpuburn:' | tail -1 || echo 'no start line yet')"
  done ;;
stop)
  [ -n "$GPUS" ] || die "usage: stop <gpus|all>"
  if [ "$GPUS" = all ]; then names=$(docker ps --format '{{.Names}}' --filter label=yihou-gpuburn=1 | grep "^${PREFIX}")
  else names=$(for g in $(expand "$GPUS"); do echo "${PREFIX}${g}"; done); fi
  for n in $names; do docker stop "$n" >/dev/null 2>&1 && echo "$n: stopped" || echo "$n: not running"; done ;;
status)
  echo "host=$(hostname)"
  ids=$(docker ps -q --filter label=yihou-gpuburn=1)
  if [ -n "$ids" ]; then
    docker ps --filter label=yihou-gpuburn=1 --format '{{.Names}}\t{{.Status}}\t{{.Image}}'
    docker stats --no-stream --format '{{.Name}} cpu={{.CPUPerc}} mem={{.MemUsage}}' $ids
  else echo "no yihou-gpuburn containers"; fi
  # one line per GPU: busy %, power, VRAM % (VRAM held by others = not free even at 0% busy); then KFD processes
  rocm-smi --showuse --showpower --showmemuse 2>/dev/null | awk -F': ' '/^GPU\[/{g=substr($1,1,index($1,"]"))}
    /GPU use \(%\)/{u[g]=$NF} /Power \(W\)/{p[g]=$NF} /VRAM%/{v[g]=$NF; o[++n]=g}
    END{for(i=1;i<=n;i++){g=o[i]; printf "%s busy=%s%% power=%sW vram=%s%%\n", g, u[g], p[g], v[g]}}'
  rocm-smi --showpids 2>/dev/null | awk '/^PID/{f=1} f&&NF&&!/^=/' ;;
build)
  docker build -t yihou-gpuburn:rocm7.14 - <<'DOCKERFILE'
FROM python:3.12-slim
ARG IDX=https://download.pytorch.org/whl/rocm7.14
RUN pip install --no-cache-dir --no-deps "torch==2.14.1+rocm7.14" --index-url $IDX \
 && pip install --no-cache-dir --index-url $IDX --extra-index-url https://pypi.org/simple \
      "rocm[libraries,device-gfx942,device-gfx950]==7.14.*" typing-extensions filelock sympy networkx jinja2 fsspec
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 libnuma1 libelf1 libdrm2 && apt-get clean
ENTRYPOINT ["python3"]
DOCKERFILE
  ;;
*) die "unknown action $ACT" ;;
esac
