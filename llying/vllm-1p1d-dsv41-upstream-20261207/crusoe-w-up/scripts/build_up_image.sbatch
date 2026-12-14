#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-build-up
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH --gres gpu:4
#SBATCH -c 118
#SBATCH --mem 400G
#SBATCH -t 03:00:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w-up/logs/build-up-%j.out
# Build the upstream engine image on crusoe the official way (12-14): kit-up = Infera llying/dsv41-upstream-wip 3e836a927,
# VLLM_SOURCE=main (nightly c0e35334 + vLLM 899943466 + the vllm-prs.txt PR commits, no runtime patches), then check
#   1. the tag build_image.sh prints is the AUS one (env.sh IMAGE),
#   2. /opt/vllm/VLLM_BUILD_INFO lists 22 PR commits incl. the split comm stream fix,
#   3. the image's copies of the files overlay/u16 and overlay/rope replace equal their base/ (the overlays were cut
#      against this image on AUS); the aiter files the rope overlay replaces: version and md5 printed,
# and save it to env.sh IMAGE_TAR for the queue jobs. The last line is "BUILD OK <tag>" or "BUILD FAILED: <why>".
# Half a node (4 GPUs, 118 CPUs) as the earlier crusoe builds: the first layer compiles vLLM's gfx950 extensions with
# MAX_JOBS=$(nproc) inside dockerd (outside the job's cgroup); no build cache on crusoe for this base.
#   sbatch -A amd-agentx -q amd-burst-qos w-up/scripts/build_up_image.sbatch
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
source $W/scripts/env.sh
J=${SLURM_JOB_ID:-nojob}
fail() { echo "BUILD FAILED: $*"; exit 1; }
g=$(tr ',' '\n' <<<"${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-${GPU_DEVICE_ORDINAL:-}}}" | grep -E '^[0-7]$' | head -1)
[[ -n "$g" ]] || fail "the job named no GPU"
echo "== $(ts) $(hostname -s) job $J GPU $g; kit $(git -C "$REPO" log --oneline -1); expect $IMAGE"
git -C "$REPO" diff --quiet HEAD || fail "kit-up has local changes"

if docker image inspect "$IMAGE" > /dev/null 2>&1; then
    echo "-- $IMAGE already on this node: not rebuilt"
else
    t0=$SECONDS
    ( cd "$REPO" && VLLM_SOURCE=main HIP_VISIBLE_DEVICES=$g bash examples/vllm_1p1d_dsv41_flash/build_image.sh ) > "$W/logs/build-up-$J.build.log" 2>&1
    rc=$?
    tag=$(tail -1 "$W/logs/build-up-$J.build.log")
    echo "-- build rc=$rc in $(( (SECONDS - t0) / 60 )) min; last line: $tag"
    grep -E '^\[build\]' "$W/logs/build-up-$J.build.log"
    (( rc == 0 )) || fail "build_image.sh rc=$rc: $(tail -3 "$W/logs/build-up-$J.build.log" | tr '\n' ' ')"
    [[ "$tag" == "$IMAGE" ]] || fail "built tag $tag, expected $IMAGE"
fi

echo "== /opt/infera/BUILD_INFO"; docker run --rm --entrypoint cat "$IMAGE" /opt/infera/BUILD_INFO
echo "== /opt/vllm/VLLM_BUILD_INFO"; docker run --rm --entrypoint cat "$IMAGE" /opt/vllm/VLLM_BUILD_INFO > "$W/logs/build-up-$J.vllm_build_info" 2>&1
cat "$W/logs/build-up-$J.vllm_build_info"
n=$(head -1 "$W/logs/build-up-$J.vllm_build_info" | grep -oE '\+ [0-9]+ PR commits' | grep -oE '[0-9]+')
[[ "$n" == 22 ]] || fail "VLLM_BUILD_INFO lists ${n:-?} PR commits, expected 22"
grep -q 'Split AG/RS: plain stream for the collectives when compute has all CUs' "$W/logs/build-up-$J.vllm_build_info" \
    || fail "VLLM_BUILD_INFO lacks the split comm stream fix"

# overlay file name -> path under /opt/vllm (the mapping of arms/u16-dmo.sh)
opath() {
    case $1 in
        vllm__aiter_ops.py) echo vllm/_aiter_ops.py ;;
        vllm_envs.py) echo vllm/envs.py ;;
        vllm_distributed_device_communicators_*) echo vllm/distributed/device_communicators/${1#vllm_distributed_device_communicators_} ;;
        vllm_model_executor_layers_fused_moe_experts_*) echo vllm/model_executor/layers/fused_moe/experts/${1#vllm_model_executor_layers_fused_moe_experts_} ;;
        vllm_model_executor_layers_fused_moe_prepare_finalize_*) echo vllm/model_executor/layers/fused_moe/prepare_finalize/${1#vllm_model_executor_layers_fused_moe_prepare_finalize_} ;;
        vllm_model_executor_layers_fused_moe_*) echo vllm/model_executor/layers/fused_moe/${1#vllm_model_executor_layers_fused_moe_} ;;
        vllm_models_deepseek_v41_amd_*) echo vllm/models/deepseek_v41/amd/${1#vllm_models_deepseek_v41_amd_} ;;
        vllm_models_deepseek_v4_amd_*) echo vllm/models/deepseek_v4/amd/${1#vllm_models_deepseek_v4_amd_} ;;
        *) return 1 ;;
    esac
}
tmp=$(mktemp -d /tmp/build-up-$J.XXXX)
bad=0
for ov in u16 rope; do
    for f in "$W/overlay/$ov/base"/*; do
        n=$(basename "$f"); p=$(opath "$n") || { echo "  $ov: unmapped $n"; bad=$((bad + 1)); continue; }
        docker run --rm --entrypoint cat "$IMAGE" "/opt/vllm/$p" > "$tmp/x" 2> /dev/null
        if cmp -s "$f" "$tmp/x"; then echo "  $ov base ok  $p"; else echo "  $ov base DIFFERS  $p"; bad=$((bad + 1)); fi
    done
done
rm -rf "$tmp"
(( bad == 0 )) || fail "$bad overlay base file(s) differ from the image"
docker run --rm --entrypoint bash "$IMAGE" -c 'd=/usr/local/lib/python3.14/dist-packages/aiter; pip list 2>/dev/null | grep -iE "^(amd-)?aiter "; \
    md5sum $d/ops/triton/attention/sparse_mla.py $d/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py'

if [[ ! -s "$IMAGE_TAR" ]]; then
    t0=$SECONDS
    timeout 1800 docker save -o "$IMAGE_TAR.part" "$IMAGE" && mv "$IMAGE_TAR.part" "$IMAGE_TAR" || { rm -f "$IMAGE_TAR.part"; fail "docker save failed"; }
    echo "-- saved $IMAGE_TAR ($(du -h "$IMAGE_TAR" | cut -f1)) in $((SECONDS - t0)) s"
else
    echo "-- $IMAGE_TAR already exists ($(du -h "$IMAGE_TAR" | cut -f1)): not overwritten"
fi
echo "BUILD OK $IMAGE"
