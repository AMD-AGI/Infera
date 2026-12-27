#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-build-ex
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH --gres gpu:4
#SBATCH -c 118
#SBATCH --mem 400G
#SBATCH -t 04:00:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w-up/logs/build-ex-%j.out
# Build the Infera example image the official way (12-18): kit-ex = branch llying/ex-dsv41-upstream (Infera main merged,
# vLLM main 44d15cc43 + vllm-prs.txt on the nightly-44d15cc43 base), then check
#   1. /opt/vllm's tree equals the local replay of vllm-prs.txt (/tmp/ex-sim-wt3 on the login node: EXPECT_TREE),
#   2. VLLM_BUILD_INFO lists 30 PR commits,
#   3. engine/dmoe_table.py runs in the image on one GPU and replaces the three decode rows,
#   4. libumbp_vmm_pool.so, MORI's umbp_standalone_server and the versions of aiter / MORI / Mooncake,
# print the nightly's RepoDigests (for build_image.sh's pin) and save the image to /shared_nfs/liyingli/images.
# The last line is "BUILD OK <tag>" or "BUILD FAILED: <why>".
#   EXPECT_TREE=<sha> sbatch -A amd-agentx -q amd-agentx-qos w-up/scripts/build_ex_image.sbatch
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
REPO=/shared_nfs/liyingli/vllm-pd-dpsk/kit-ex
K=$REPO/examples/vllm_1p1d_dsv41_flash
J=${SLURM_JOB_ID:-nojob}
ts() { date -u +%FT%TZ; }
fail() { echo "BUILD FAILED: $*"; exit 1; }
g=$(tr ',' '\n' <<<"${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-${GPU_DEVICE_ORDINAL:-}}}" | grep -E '^[0-7]$' | head -1)
[[ -n "$g" ]] || fail "the job named no GPU"
[[ -n "${EXPECT_TREE:-}" ]] || fail "EXPECT_TREE is not set"
echo "== $(ts) $(hostname -s) job $J GPU $g; kit $(git -C "$REPO" log --oneline -1)"
git -C "$REPO" diff --quiet HEAD -- infera rust deploy/docker pyproject.toml "$K" || fail "kit-ex has local changes"

# Docker Hub pulls with a stale login token fail even for public images: pull the bases first, anonymously on failure.
pull_image() {
    docker image inspect "$1" > /dev/null 2>&1 && return 0
    timeout 1800 docker pull -q "$1" && return 0
    local d; d="$(mktemp -d)"; DOCKER_CONFIG="$d" timeout 1800 docker pull -q "$1"; local rc=$?; rm -rf "$d"; return $rc
}
for im in vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8 docker.io/library/rust:1-bookworm; do
    pull_image "$im" || fail "cannot pull $im"
done
echo "-- $(ts) base images present"

t0=$SECONDS
( cd "$REPO" && VLLM_SOURCE=main HIP_VISIBLE_DEVICES=$g bash "$K/build_image.sh" ) > "$W/logs/build-ex-$J.build.log" 2>&1
rc=$?
tag=$(tail -1 "$W/logs/build-ex-$J.build.log")
echo "-- $(ts) build rc=$rc in $(( (SECONDS - t0) / 60 )) min; last line: $tag"
grep -E '^\[build\]|applied PR|VERIFY|does not apply|is not on PR' "$W/logs/build-ex-$J.build.log" | tail -45
(( rc == 0 )) || fail "build_image.sh rc=$rc: $(tail -3 "$W/logs/build-ex-$J.build.log" | tr '\n' ' ')"
[[ "$tag" == infera-vllm-dsv41:* ]] || fail "unexpected last line $tag"

echo "== nightly RepoDigests"
docker image inspect --format '{{json .RepoDigests}}' vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
echo "== /opt/infera/BUILD_INFO"; docker run --rm --entrypoint cat "$tag" /opt/infera/BUILD_INFO
docker run --rm --entrypoint cat "$tag" /opt/vllm/VLLM_BUILD_INFO > "$W/logs/build-ex-$J.vllm_build_info" 2>&1
echo "== /opt/vllm/VLLM_BUILD_INFO"; cat "$W/logs/build-ex-$J.vllm_build_info"
n=$(head -1 "$W/logs/build-ex-$J.vllm_build_info" | grep -oE '\+ [0-9]+ PR commits' | grep -oE '[0-9]+')
[[ "$n" == 30 ]] || fail "VLLM_BUILD_INFO lists ${n:-?} PR commits, expected 30"
tree=$(docker run --rm --entrypoint bash "$tag" -c 'git config --global --add safe.directory /opt/vllm; git -C /opt/vllm rev-parse HEAD^{tree}')
echo "== /opt/vllm tree $tree (expected $EXPECT_TREE)"
[[ "$tree" == "$EXPECT_TREE" ]] || fail "/opt/vllm tree $tree differs from the local replay $EXPECT_TREE"

echo "== versions and UMBP pieces"
docker run --rm --entrypoint bash "$tag" -c '
    python3 -c "import vllm, aiter; print(\"vllm\", vllm.__version__); print(\"aiter\", getattr(aiter, \"__version__\", \"?\"))" 2>&1 | grep -E "^(vllm|aiter) "
    pip list 2>/dev/null | grep -iE "^(amd-aiter|aiter|mori|amd-mori|mooncake|torch) " || true
    ls -la /usr/local/lib/libumbp_vmm_pool.so /usr/local/lib/libhip_gem_alloc.so
    P=$(python3 -c "import mori, os; print(os.path.dirname(mori.__file__))"); ls -la $P/umbp_standalone_server' \
    || fail "UMBP pieces missing"

echo "== engine/dmoe_table.py in the image (GPU $g)"
gids=(); for grp in video render; do gid=$(getent group "$grp" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
docker run --rm --device=/dev/kfd --device=/dev/dri "${gids[@]}" -e HIP_VISIBLE_DEVICES=$g \
    -v "$K:$K:ro" --entrypoint python3 "$tag" "$K/engine/dmoe_table.py" --map 4096=2048,512=256,8=2 --out /tmp/dmoe.csv \
    > "$W/logs/build-ex-$J.dmoe.log" 2>&1
rc=$?
cut -c1-300 "$W/logs/build-ex-$J.dmoe.log" | tail -8
(( rc == 0 )) || fail "dmoe_table.py rc=$rc"
grep -q "^dmoe_table: 3 rows" "$W/logs/build-ex-$J.dmoe.log" || fail "dmoe_table.py did not replace exactly 3 rows"

tar=/shared_nfs/liyingli/images/${tag//[:\/]/_}.tar
echo "== $(ts) saving $tar"
docker save "$tag" -o "$tar.tmp" && mv "$tar.tmp" "$tar" || fail "docker save failed"
ls -la "$tar"
echo "BUILD OK $tag"
