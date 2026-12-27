#!/usr/bin/env bash
# unit_t4up2_env7.sh (12-17): the 7 tests of tests/v1/kv_connector/unit/test_multi_connector.py that failed in all three
# passes of cr-T4UP2-unit-1217T0308 for environment reasons, run again with the environment fixed:
#   - 6 load meta-llama/Llama-3.2-1B-Instruct, a gated repo (401 without a token; no copy on NFS). We use the public copy
#     unsloth/Llama-3.2-1B-Instruct (same weights), placed in a Hugging Face cache on NFS under the meta-llama repo id and
#     the revision the tests asked for, and run with HF_HUB_OFFLINE=1, so the test files stay unchanged;
#   - test_multi_connector_mixed_hma_disables_hybrid_kv_cache imports test_nixl_connector, which needs ray: pip install.
#     It then loads Qwen/Qwen3-0.6B (public), which the offline run must find in the same cache (cr-T4UP2-env7-1217T0543
#     failed there), so it is cached as well.
# Same image, trees and copied-file lists as that run (its logs/t4/RUN/tree-* and files-*.txt), same three passes:
# pr72397 (ba8b00b4e2), pr72396 (556e1bbced), pr73258 (7a4bbc2d72). ONLY=<test function> runs just that test.
#   GPUS=<physical id> RUN=<name> [ONLY=<test>] bash scripts/unit_t4up2_env7b.sh        (from scripts/unit_t4up2_env7b.sbatch)
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
source $W/scripts/env.sh
SRC=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/wt/t4-up2
HEADC=ba8b00b4e2 SPF=556e1bbced BASE=7a4bbc2d72
PREV=$W/logs/t4/cr-T4UP2-unit-1217T0308
IMG=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
HFC=/shared_nfs/liyingli/models/hf-cache-llama32-1b
REPO=$HFC/hub/models--meta-llama--Llama-3.2-1B-Instruct
REV=9213176726f574b556790deb65791e0c5aa438b6
RUN=${RUN:-t4up2-env7-nojob}
LD=$W/logs/t4/$RUN; mkdir -p "$LD" && chmod 777 "$LD"
say() { echo "$(ts) psingle-unit t4up2-env7 $RUN: $*" | tee -a $W/logs/summary.log; }
fail() { say "UNIT T4UP2-ENV7 FAILED: $*"; exit 1; }
[[ $(git -C "$SRC" rev-parse --short=10 HEAD) == "$HEADC" ]] || fail "t4-up2 is not at $HEADC"
git -C "$SRC" diff --quiet HEAD || fail "t4-up2 has local changes"
for f in "$PREV/files-$HEADC.txt" "$PREV/files-$SPF.txt" "$PREV/files-$BASE.txt"; do [[ -s $f ]] || fail "missing $f"; done
for d in "$PREV/tree-$SPF" "$PREV/tree-$BASE"; do [[ -d $d/vllm && -d $d/tests ]] || fail "missing $d"; done
G=${GPUS:?GPUS=<physical GPU id>}
gids=(); for x in video render; do gid=$(getent group "$x" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
docker image inspect "$IMG" > /dev/null 2>&1 || timeout 2400 docker pull -q "$IMG" > "$LD/pull.log" 2>&1 || fail "cannot pull $IMG"

SNAP=$REPO/snapshots/$REV
if [[ ! -s $SNAP/model.safetensors ]]; then
    mkdir -p "$SNAP" "$REPO/refs" && chmod -R 755 "$HFC"
    t0=$SECONDS
    docker run --rm --network=host --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/tmp/hf -e HF_HUB_OFFLINE=0 \
        -v "$SNAP":/out --entrypoint python3 "$IMG" -c '
from huggingface_hub import snapshot_download
snapshot_download("unsloth/Llama-3.2-1B-Instruct", local_dir="/out", allow_patterns=["*.json", "*.safetensors"])
' > "$LD/download.log" 2>&1 || fail "download of unsloth/Llama-3.2-1B-Instruct: $(tail -1 "$LD/download.log" | cut -c1-200)"
    rm -rf "$SNAP/.cache"
    say "downloaded unsloth/Llama-3.2-1B-Instruct in $((SECONDS - t0)) s"
fi
printf %s "$REV" > "$REPO/refs/main"
say "model: $(cd "$SNAP" && ls | tr '\n' ' ')($(du -sh "$SNAP" | cut -f1)); config $(sha256sum "$SNAP/config.json" | cut -c1-12)"
QREPO=$HFC/hub/models--Qwen--Qwen3-0.6B
if ! ls "$QREPO"/snapshots/*/model.safetensors > /dev/null 2>&1; then
    t0=$SECONDS
    docker run --rm --network=host --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/tmp/hf -e HF_HUB_OFFLINE=0 \
        -v "$HFC/hub":/hub --entrypoint python3 "$IMG" -c '
from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen3-0.6B", cache_dir="/hub", allow_patterns=["*.json", "*.safetensors", "*.txt"]))
' > "$LD/download-qwen.log" 2>&1 || fail "download of Qwen/Qwen3-0.6B: $(tail -1 "$LD/download-qwen.log" | cut -c1-200)"
    chmod -R a+rX "$QREPO"
    say "downloaded Qwen/Qwen3-0.6B in $((SECONDS - t0)) s"
fi
say "model: Qwen/Qwen3-0.6B revision $(cat "$QREPO/refs/main"): $(cd "$QREPO"/snapshots/* && ls | tr '\n' ' ')"

TESTS=(tests/v1/kv_connector/unit/test_multi_connector.py::test_failed_load_model_recomputes
       tests/v1/kv_connector/unit/test_multi_connector.py::test_async_lookup_model_makes_progress
       tests/v1/kv_connector/unit/test_multi_connector.py::test_multi_example_connector_consistency
       tests/v1/kv_connector/unit/test_multi_connector.py::test_multi_connector_mixed_hma_disables_hybrid_kv_cache)
if [[ -n ${ONLY:-} ]]; then
    TESTS=(tests/v1/kv_connector/unit/test_multi_connector.py::$ONLY)
    grep -q "def $ONLY(" "$SRC/tests/v1/kv_connector/unit/test_multi_connector.py" || fail "no test $ONLY"
fi
usum() { grep -aE '^(=+ )?[0-9]+ (passed|failed|error)|(passed|failed|skipped|error)(,| in )' "$1" | tail -1 | tr -s '=' | cut -c1-200; }
run() {
    local name=$1 tree=$2 files=$3 t0=$SECONDS rc
    timeout 3600 docker run --rm --name lyl-dsv41-t4up2-env7b-$name --network=host --shm-size=64G \
        --device=/dev/kfd --device=/dev/dri "${gids[@]}" --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
        --ulimit memlock=-1:-1 -e HIP_VISIBLE_DEVICES=$G -e CUDA_VISIBLE_DEVICES=$G -e VLLM_ROCM_USE_AITER=1 \
        -e PYTHONUNBUFFERED=1 -e HF_HUB_OFFLINE=1 -e HF_HUB_CACHE=/hfcache/hub -v "$HFC":/hfcache:ro \
        -v "$tree":/tree:ro -v "$files":/files.txt:ro --entrypoint bash "$IMG" -c '
          VD=$(python3 -c "import os, vllm; print(os.path.dirname(vllm.__file__))") || exit 3
          n=0; while read -r f; do mkdir -p "$(dirname "${VD%/vllm}/$f")"; cp "/tree/$f" "${VD%/vllm}/$f" || exit 3; n=$((n + 1)); done < /files.txt
          echo "copied $n files over $VD"
          mkdir -p /vllm-tests && cp -r /tree/tests /tree/pyproject.toml /vllm-tests/ && cd /vllm-tests
          pip install -q "pytest>=9.2.0" pytest-asyncio pytest-forked pytest-timeout tblib > /tmp/pip.log 2>&1 || tail -3 /tmp/pip.log
          pip install -q ray > /tmp/pip-ray.log 2>&1; echo "pip install ray rc=$? ($(python3 -c "import ray; print(ray.__version__)" 2>&1 | tail -1))"
          python3 -m pytest -p no:cacheprovider -q -rfEs --timeout=900 "$@"' _ "${TESTS[@]}" > "$LD/unit-$name.log" 2>&1
    rc=$?
    say "$name rc=$rc in $((SECONDS - t0)) s: $(grep -a -m1 'pip install ray' "$LD/unit-$name.log"); $(usum "$LD/unit-$name.log")"
}
say "start: ${ONLY:-7 tests of test_multi_connector.py} with the models cached and ray installed; GPU $G"
run pr72397 "$SRC" "$PREV/files-$HEADC.txt"
run pr72396 "$PREV/tree-$SPF" "$PREV/files-$SPF.txt"
run pr73258 "$PREV/tree-$BASE" "$PREV/files-$BASE.txt"
for n in pr72397 pr72396 pr73258; do
    grep -aE '^(FAILED|ERROR) ' "$LD/unit-$n.log" | sed 's/ - .*//' | sort > "$LD/fail-$n.txt"
done
ours=$(comm -23 "$LD/fail-pr72397.txt" "$LD/fail-pr72396.txt" | wc -l)
preview=$(comm -23 "$LD/fail-pr72396.txt" "$LD/fail-pr73258.txt" | wc -l)
say "done: failing pr72397 / pr72396 / pr73258 = $(wc -l < "$LD/fail-pr72397.txt") / $(wc -l < "$LD/fail-pr72396.txt") / $(wc -l < "$LD/fail-pr73258.txt"); only with our commits $ours, only with the preview $preview$( (( ours + preview )) && echo ' FAIL')"
exit 0
