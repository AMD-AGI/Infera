#!/usr/bin/env bash
# idx_bench.sh GPU OUT IMG...: scripts/idx_bench.py in each image on one GPU of a job of ours, twice around (A B C A B C).
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up; source $W/scripts/env.sh; G=$1 O=$2; shift 2; mkdir -p $O; chmod 777 $O
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
for im in "$@"; do
  docker image inspect "$im" > /dev/null 2>&1 && continue
  t=/shared_nfs/liyingli/images/${im//[:\/]/_}.tar; echo "$(ts) loading $im"
  if [ -s "$t" ]; then timeout 1800 docker load -i "$t" > /dev/null 2>&1; else pull_image "$im" > /dev/null 2>&1; fi
  docker image inspect "$im" > /dev/null 2>&1 || { echo "BENCH FAILED: no image $im"; exit 1; }
done
for rep in 1 2; do i=0; for im in "$@"; do i=$((i + 1)); f=$O/bench-$i-$rep.jsonl
  timeout 900 docker run --rm --name lyl-dsv41-idxb --network none --shm-size 16g --device=/dev/kfd --device=/dev/dri "${gids[@]}" --security-opt seccomp=unconfined \
    -e HIP_VISIBLE_DEVICES=$G -e AITER_TRITON_LOG_LEVEL=ERROR -e ZERO_K=${ZERO_K:-0} -v $W/scripts/idx_bench.py:/b.py:ro --entrypoint python3 "$im" /b.py ${CASES:-} > $f 2> $f.err
  echo "$(ts) rep $rep image $i rc=$? $(grep -c '"case"' $f) cases"; done; done; echo "BENCH DONE $O"
