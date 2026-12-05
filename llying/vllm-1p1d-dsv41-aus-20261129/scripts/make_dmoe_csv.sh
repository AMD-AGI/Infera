#!/usr/bin/env bash
# Run scripts/make_dmoe_csv.py in the engine image on one GPU (aiter needs the device for its table lookup) and write
# w/tune/dmoe/<tag>/{tuned_fmoe.csv,aiter_config_fmoe.env,README}. Prints RESULT PASS|FAIL from the built-in verification.
#   GPU=0 bash scripts/make_dmoe_csv.sh <tag> --map 4096=2048,8192=2048
#   GPU=0 bash scripts/make_dmoe_csv.sh <tag> --row "4096:64|t64x128x256_w3_bnt0_gui|N:t64x128x128_atomic"
#   GPU=0 bash scripts/make_dmoe_csv.sh <tag> --act fp4 --map 4096=2048 --verify-only $W/tune/dmoe/<tag>/tuned_fmoe.csv
#   (the last RESULT line of make.log counts)
set -uo pipefail
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
source "$W/scripts/env.sh"
TAG=${1:?usage: GPU=<n> bash scripts/make_dmoe_csv.sh <tag> --map T=S[,..] | --row ...}; shift
OUT=$W/tune/dmoe/$TAG
mkdir -p "$OUT" && chmod 777 "$OUT"
docker image inspect "$IMAGE" > /dev/null 2>&1 || timeout 1800 docker load -i "$IMAGE_TAR" > /dev/null 2>&1
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
timeout 1200 docker run --rm --name "lyl-dmoecsv-$TAG" --ipc=host --network=host --device=/dev/kfd --device=/dev/dri "${gids[@]}" \
    -e HIP_VISIBLE_DEVICES="${GPU:-${ROCR_VISIBLE_DEVICES:-0}}" -e PYTHONPATH= -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$W/scripts:$W/scripts:ro" -v "$OUT:$OUT" -w /tmp --entrypoint python3 "$IMAGE" \
    -u "$W/scripts/make_dmoe_csv.py" --out "$OUT" "$@" 2>&1 | tee -a "$OUT/make.log"   # appended: a --verify-only rerun adds its verdict
grep "^RESULT" "$OUT/make.log" | tail -1 | grep -q "PASS"
