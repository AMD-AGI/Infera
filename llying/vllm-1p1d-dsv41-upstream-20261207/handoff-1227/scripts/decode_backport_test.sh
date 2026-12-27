#!/usr/bin/env bash
# Run a decode-backport unit test (scripts/d_topk_single_test.py, scripts/d_smla_flydsl_test.py) in the engine image on
# one HIP GPU (${GPU:-2}) of the given node, with the vendored aiter#8366 files mounted into the image's aiter.
#   srun --jobid=<job> --overlap -w <node> -N1 bash scripts/decode_backport_test.sh <name> <test.py> [VAR=value ...]
# crusoe: any GPU of our own job (the queue passes one). Log: logs/d-backports/<name>.log. VAR=value pairs go into the container.
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
NAME=${1:?name}; TEST=${2:?test.py}; shift 2
GPU=${GPU:-2}
case "$GPU" in [0-7]) ;; *) echo "GPU must be one index 0-7"; exit 2;; esac
IMAGE=${IMAGE:-infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2}
SP=/usr/local/lib/python3.12/dist-packages
V=$W/instr/vendor/aiter8366-468965bd/aiter/ops/flydsl
envs=(); for kv in "$@"; do envs+=(-e "$kv"); done
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
mkdir -p "$W/logs/d-backports"
timeout 1500 docker run --rm --name "lyl-dbp-$NAME" --device /dev/kfd --device /dev/dri "${gids[@]}" --network host \
    --ipc host --memory 60g -e HIP_VISIBLE_DEVICES="$GPU" -e PYTHONPATH= -e PYTHONDONTWRITEBYTECODE=1 "${envs[@]}" \
    -v "$W:$W:ro" -w /tmp \
    -v "$V/sparse_mla_decode_fp8_h64.py:$SP/aiter/ops/flydsl/sparse_mla_decode_fp8_h64.py:ro" \
    -v "$V/kernels/sparse_mla_decode_fp8_h64.py:$SP/aiter/ops/flydsl/kernels/sparse_mla_decode_fp8_h64.py:ro" \
    --entrypoint python3 "$IMAGE" -u "$W/scripts/$TEST" 2>&1 | tee "$W/logs/d-backports/$NAME.log"
rc=${PIPESTATUS[0]}; docker rm -f "lyl-dbp-$NAME" >/dev/null 2>&1; exit $rc
