#!/usr/bin/env bash
# Queue entry: 1-GPU DSA sparse-MLA prefill bench (scripts/bench_sparse_mla_prefill.py) on the B0 image, with the
# prefill role's mounts and SGLANG_* env of config/B0bestixpggdf-fp4idx-tk.env plus the patches-smla copy of
# kernels/ops/attention/dsa/triton_sparse_mla.py (default behaviour unchanged; adds pinned-config and compact-KV paths).
#   bench_sparse_mla_prefill.sh NAME [ARGS...]      e.g. NAME --ctx 500000 --ctx 131072,131072,131072,131072
# GPU=<n> picks the device (default 0). Extra SGLANG_SMLA_* variables in the caller's env are passed through.
set -uo pipefail
W=/home/liyingli/bench_agentx/sglang-main-20261203
name=${1:?name}; shift
O=$W/results/$name; mkdir -p "$O"
read -r IMAGE IMAGE_TAR < "$W/image/image-main.txt"
CTR=lyl-smla-bench
PKG=/sgl-workspace/sglang/python/sglang
say() { echo "$(date -u +%FT%TZ) [$name] $*" | tee -a "$W/results/summary.txt" >> "$O/summary.txt"; }
say "start on $(hostname -s), image $IMAGE, args: $*"
docker image inspect "$IMAGE" > /dev/null 2>&1 || docker load -i "$IMAGE_TAR" > /dev/null 2>&1 || { say "image load failed"; exit 1; }
docker rm -f "$CTR" > /dev/null 2>&1
mounts=$(source "$W/config/B0bestixpggdf-fp4idx-tk.env" > /dev/null 2>&1; echo "$PREFILL_MOUNT_EXTRA")
envs=$(source "$W/config/B0bestixpggdf-fp4idx-tk.env" > /dev/null 2>&1; echo "$PREFILL_ENV_EXTRA")
margs=(); for m in $mounts; do margs+=(-v "$m"); done
eargs=(); for e in $envs; do [[ "$e" == SGLANG_* ]] && eargs+=(-e "$e"); done
for e in $(env | grep '^SGLANG_SMLA_' || true); do eargs+=(-e "$e"); done
timeout 2700 docker run --rm --name "$CTR" --network host --ipc host \
    --device /dev/kfd --device /dev/dri --group-add video --group-add render \
    --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES="${GPU:-0}" "${eargs[@]}" "${margs[@]}" \
    -v "$W/patches-smla/kernels/ops/attention/dsa/triton_sparse_mla.py:$PKG/kernels/ops/attention/dsa/triton_sparse_mla.py:ro" \
    -v "$W/scripts/bench_sparse_mla_prefill.py:/smlabench/bench_sparse_mla_prefill.py:ro" \
    -w /smlabench --entrypoint python3 "$IMAGE" -u /smlabench/bench_sparse_mla_prefill.py "$@" > "$O/bench.txt" 2>&1
rc=$?
grep -E "^(===|prod|ragged/|gather/|transform/|fastest|end-to-end|fp32|KV pool|device)" "$O/bench.txt" | tail -n 40 | while read -r l; do say "$l"; done
say "end rc=$rc"
exit $rc
