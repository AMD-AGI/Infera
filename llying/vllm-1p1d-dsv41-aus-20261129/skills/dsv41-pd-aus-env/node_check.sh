#!/usr/bin/env bash
# node_check.sh: read-only pre-flight for DSV4.1-Flash 1P1D on an AUS MI355X node. Run on the compute node:
#   srun --jobid=<job> --overlap -w <node> -N1 bash <this file>
# SKIP_GPU_QUERY=1 skips the per-GPU free-memory query (use it while a round is running). Changes nothing; prints OK / WARN / FAIL lines and a summary. Override paths with IMAGE / MODEL / NODE_CACHE / IMAGE_TAR.
IMAGE=${IMAGE:-infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2}
IMAGE_TAR=${IMAGE_TAR:-/perf_apps/liyingli/images/infera-vllm-dsv41_054985cc1e03-nightly-9c1d45c2.tar}
MODEL=${MODEL:-/perf_apps/data/models/DeepSeek-V4.1-Flash}
NODE_CACHE=${NODE_CACHE:-/scratch/liyingli/dsv41opt-cache}
GID_INDEX=${MC_GID_INDEX:-1}
fail=0; warn=0
ok() { echo "OK    $*"; }; wr() { echo "WARN  $*"; warn=$((warn+1)); }; ko() { echo "FAIL  $*"; fail=$((fail+1)); }

echo "== $(hostname -s)  $(date -u +%FT%TZ)"
v=$(cut -d. -f1,2 /sys/module/amdgpu/version 2>/dev/null)
[ -n "$v" ] && ok "amdgpu $v -> MR_MODE $( [ "$(printf '%s\n6.19\n' "$v" | sort -V | head -1)" = 6.19 ] && echo gem || echo peermem)" || ko "amdgpu version unreadable"

others=$(docker ps --format '{{.Names}} {{.Image}}' 2>/dev/null | grep -v '^lyl-')
[ -z "$others" ] && ok "no foreign containers" || wr "foreign containers running (docker stop them before the round): $(echo "$others" | tr '\n' ';')"
mine=$(docker ps --format '{{.Names}}' 2>/dev/null | grep '^lyl-' | tr '\n' ' ')
[ -n "$mine" ] && wr "our containers already running: $mine (a round in progress?)"

if docker image inspect "$IMAGE" >/dev/null 2>&1; then ok "image $IMAGE present"
elif [ -s "$IMAGE_TAR" ]; then wr "image missing; load it: docker load -i $IMAGE_TAR"
else ko "image missing and no tar at $IMAGE_TAR"; fi

[ -r "$MODEL/config.json" ] && ok "model $MODEL readable" || ko "model not readable at $MODEL"

d=$(dirname "$NODE_CACHE")
if [ -d "$NODE_CACHE" ] && [ -w "$NODE_CACHE" ]; then ok "NODE_CACHE $NODE_CACHE writable"
elif [ -w "$d" ] || [ ! -e "$d" ] && [ -w "$(dirname "$d")" ]; then wr "NODE_CACHE missing: mkdir -p $NODE_CACHE/agentx-runtime && chmod -R 777 $NODE_CACHE"
else ko "cannot create NODE_CACHE under $d (root-owned?) - pick another dir"; fi

read -r tot used free shared bc avail < <(free -g | awk '/Mem:/ {print $2,$3,$4,$5,$6,$7}')
echo "      memory GB: total $tot used $used free $free buff/cache $bc available $avail"
[ "${bc:-0}" -gt 500 ] && wr "page cache ${bc} GB > 500: run node_prime.sh 300 before the first round" || ok "page cache ${bc} GB"

for f in /sys/class/drm/card*/device/mem_info_gtt_total; do
  c=$(basename "$(dirname "$(dirname "$f")")")
  u=$(cat "$(dirname "$f")/mem_info_gtt_used" 2>/dev/null); t=$(cat "$f")
  echo "      $c GTT used $((u/1073741824)) / $((t/1073741824)) GiB"
done 2>/dev/null | head -8
g1=$(cat /sys/class/drm/card1/device/mem_info_gtt_used 2>/dev/null)
[ -n "$g1" ] && [ $((g1/1073741824)) -gt 100 ] && wr "card1 GTT already $((g1/1073741824)) GiB in use before the round (leftover VMM allocations?)"

ip=$(ip -4 -o addr show dev fenic 2>/dev/null | awk '{print $4}' | cut -d/ -f1)
[ -n "$ip" ] && ok "fenic data-plane IP $ip" || ko "no IPv4 on interface fenic"
n=0
for p in /sys/class/infiniband/ionic_*/ports/1; do
  [ -e "$p" ] || continue
  st=$(cat "$p/state" 2>/dev/null); gid=$(cat "$p/gids/$GID_INDEX" 2>/dev/null)
  case "$st" in *ACTIVE*) n=$((n+1));; esac
  case "$gid" in *ffff*) ;; *) wr "$(basename "$(dirname "$(dirname "$p")")") gid[$GID_INDEX]=$gid is not IPv4-mapped";; esac
done
[ "$n" -eq 8 ] && ok "8 ionic rails ACTIVE (gid index $GID_INDEX)" || wr "$n ionic rails ACTIVE (expected 8)"

for gname in video render; do getent group "$gname" >/dev/null || wr "group $gname does not resolve: use numeric gids for --group-add"; done

if [ "${SKIP_GPU_QUERY:-0}" != 1 ] && docker image inspect "$IMAGE" >/dev/null 2>&1; then
  gids=(); for g in video render; do x=$(getent group "$g" | cut -d: -f3); [ -n "$x" ] && gids+=(--group-add "$x"); done
  out=$(timeout 300 docker run --rm --device /dev/kfd --device /dev/dri "${gids[@]}" --entrypoint python3 "$IMAGE" -c '
import torch
for i in range(torch.cuda.device_count()):
    f,t=torch.cuda.mem_get_info(i); print(i, round(f/2**30), round(t/2**30))' 2>/dev/null)
  if [ -n "$out" ]; then
    echo "      HIP index / free GiB / total GiB:"; echo "$out" | sed 's/^/        /'
    for i in 0 1 4 5; do
      f=$(echo "$out" | awk -v i=$i '$1==i {print $2}')
      [ -n "$f" ] && [ "$f" -lt 250 ] && wr "HIP GPU $i has only $f GiB free (P uses 0,1, D uses 4,5)"
    done
  else wr "could not query GPUs from the image"; fi
fi

echo "== summary: $fail FAIL, $warn WARN"
exit $fail
