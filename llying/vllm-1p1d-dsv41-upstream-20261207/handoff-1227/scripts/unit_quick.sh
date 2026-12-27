#!/usr/bin/env bash
# unit_quick.sh REV GPUS OUT TEST... (12-25): the given tests of src/up/vllm's REV on the 12-25 nightly, inside a job of ours.
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up; R=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/vllm; NB=22b45754ab
IMG=vllm/vllm-openai-rocm@sha256:59fa59d672fc96b8a771e070bc4990b307d5b7995661430a6e8542d4c799e43a
REV=$1 G=$2 O=$3; shift 3; rm -rf $O; mkdir -p $O/tree; chmod 777 $O
git -C $R archive $REV vllm tests pyproject.toml | tar -x -C $O/tree; git -C $R diff --name-only --diff-filter=AMR $NB $REV -- 'vllm/*.py' > $O/files.txt
gids=(); for x in video render; do gid=$(getent group "$x" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
timeout 1500 docker run --rm --name lyl-dsv41-uq-$$ --network=host --shm-size=16G --device=/dev/kfd --device=/dev/dri "${gids[@]}" --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES=$G -e CUDA_VISIBLE_DEVICES=$G -e VLLM_ROCM_USE_AITER=1 -e HF_HUB_OFFLINE=0 -v $O/tree:/tree:ro -v $O/files.txt:/files.txt:ro --entrypoint bash $IMG -c '
  VD=$(python3 -c "import os, vllm; print(os.path.dirname(vllm.__file__))" 2> /dev/null | tail -1); while read -r f; do mkdir -p "$(dirname "${VD%/vllm}/$f")"; cp "/tree/$f" "${VD%/vllm}/$f" || exit 3; done < /files.txt
  mkdir -p /vt && cp -r /tree/tests /tree/pyproject.toml /vt/ && cd /vt; pip install -q --break-system-packages "pytest>=9.2.0" pytest-asyncio pytest-forked pytest-timeout tblib ray > /tmp/pip.log 2>&1
  python3 -m pytest -p no:cacheprovider -q -rfEs --timeout=600 "$@"' _ "$@" > $O/log 2>&1
echo "QUICK rc=$? $(tail -1 $O/log | cut -c1-200)"; grep -aE '^(FAILED|ERROR) ' $O/log | cut -c1-200
