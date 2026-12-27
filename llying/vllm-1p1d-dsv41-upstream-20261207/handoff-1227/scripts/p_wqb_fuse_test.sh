#!/usr/bin/env bash
# Run scripts/p_wqb_fuse_test.py (instr/p_wqb_fuse.py on top of instr/p_smla_rope.py) in the engine image on one HIP GPU
# ${GPUS:-2} of the given node, with both vendor dirs mounted under /opt/vpd as arms/k47-k45-pwqbfuse.sh does, $W
# read-only and the checkpoint read-only (only read with WEIGHTS=real).
#   srun --jobid=<job> --overlap -w <node> -N1 bash scripts/p_wqb_fuse_test.sh <name> [VAR=value ...]
# e.g. ... p_wqb_fuse_test.sh wqb1 WEIGHTS=real          (full run: ~10-15 min incl. the FlyDSL / Gluon compiles)
#      ... p_wqb_fuse_test.sh wqb0 NS=2048 NS_ATT=2048 TIME_NS=32768 PACKS=0   (quick bring-up)
# Log: logs/p-wqb-fuse/<name>.log. VAR=value pairs go into the container.
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
CKPT=/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash
NAME=${1:?name}; shift
GPUS=${GPUS:-2}
case "$GPUS" in [0-7]) ;; *) echo "GPUS must be one GPU index 0-7"; exit 2;; esac
IMAGE=${IMAGE:-infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2}
envs=(); for kv in "$@"; do envs+=(-e "$kv"); done
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
mkdir -p "$W/logs/p-wqb-fuse"
timeout 2400 docker run --rm --name "lyl-pwf-$NAME" --device /dev/kfd --device /dev/dri "${gids[@]}" --network host \
    --ipc host --memory 80g -e HIP_VISIBLE_DEVICES="$GPUS" -e PYTHONPATH= -e PYTHONDONTWRITEBYTECODE=1 "${envs[@]}" \
    -v "$W:$W:ro" -v "$CKPT:$CKPT:ro" \
    -v "$W/instr/vendor/aiter7997-b7c8a1cc:/opt/vpd/aiter7997-b7c8a1cc:ro" \
    -v "$W/instr/vendor/flydsl-mxpsh-q8rope:/opt/vpd/flydsl-mxpsh-q8rope:ro" -w /tmp \
    --entrypoint python3 "$IMAGE" -u "$W/scripts/p_wqb_fuse_test.py" 2>&1 | tee "$W/logs/p-wqb-fuse/$NAME.log"
rc=${PIPESTATUS[0]}; docker rm -f "lyl-pwf-$NAME" >/dev/null 2>&1; exit $rc
