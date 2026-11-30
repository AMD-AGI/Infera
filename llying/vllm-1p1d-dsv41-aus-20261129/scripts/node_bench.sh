#!/usr/bin/env bash
# node_bench.sh OUT: RCCL all-gather / reduce-scatter / peer copy at prefill's 16k-token MoE size on the P pair (0,1) and
# the D pair (4,5), per-GPU GEMM throughput, and power / clock state. Compare with crusoe (EXPERIMENT 5.x: AG/RS 3.12 /
# 3.17 ms = 53.9 / 52.9 GB/s, peer copy 2.77 ms). Runs on the node between rounds (no engine up).
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w; source $W/scripts/env.sh
out=$1
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [[ -n "$gid" ]] && gids+=(--group-add "$gid"); done
{ echo "== $(ts) $(hostname -s)"; rocm-smi --showpower --showmaxpower --showclocks 2>/dev/null | grep -E "GPU\[[0-7]\].*(Power|sclk|mclk|fclk)" | head -40
  for pair in ${PAIRS:-0,1 4,5}; do
    docker run --rm --name lyl-dsv41-bench --network host --ipc host --shm-size 16g --device /dev/kfd --device /dev/dri \
      "${gids[@]}" -e HIP_VISIBLE_DEVICES=$pair -v $W/scripts:/bench:ro --entrypoint python3 $IMAGE \
      /bench/rccl_bench.py "pair-$pair" 2>&1 | grep -E "GB/s|rror"
  done
  docker run --rm --name lyl-dsv41-bench --device /dev/kfd --device /dev/dri "${gids[@]}" \
    -e HIP_VISIBLE_DEVICES=${GEMM_GPUS:-0,1,4,5} -v $W/scripts:/bench:ro --entrypoint python3 $IMAGE /bench/gemm_bench.py 2>&1 | tail -5
  echo "== $(ts) done"; } > $out 2>&1
