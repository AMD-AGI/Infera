#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-router-build
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --mem 64G
#SBATCH -t 01:00:00
#SBATCH -D /tmp
#SBATCH -o /home/liyingli/bench_agentx/vllm-dsv41-crusoe-20261123/logs/job-%j.out
# Build + check the Infera router (session-affinity load cap) in rust:1-bookworm on a compute node:
# cargo fmt / clippy -D warnings / tests / release build -> router_bin/infera-router. Run-and-exit.
W=/home/liyingli/bench_agentx/vllm-dsv41-crusoe-20261123
ROUTER_REPO=/home/liyingli/bench_agentx/baseline/Infera-vllm-dsv41
source $W/scripts/env.sh
IMG=$RUST_IMAGE
TAR=/shared_nfs/liyingli/images/rust_1-bookworm.tar
echo "== $(ts) job $SLURM_JOB_ID on $(hostname -s): router build from $(git -C $ROUTER_REPO rev-parse --short HEAD) + worktree diff"
docker image inspect $IMG > /dev/null 2>&1 || { [ -f $TAR ] && docker load -i $TAR > /dev/null 2>&1; }
pull_image $IMG > /dev/null 2>&1 || { echo "== pull failed: $(timeout 120 docker pull $IMG 2>&1 | tail -1)"; exit 0; }
[ -f $TAR ] || docker save $IMG -o $TAR
docker run --rm --cpus 32 --memory 60g -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
    -v "$ROUTER_REPO/rust:/work/rust" -v "$W/scripts/router_build_inner.sh:/inner.sh:ro" -v "$W/${ROUTER_OUT:-router_bin}:/out" $IMG bash /inner.sh
echo "== $(ts) build rc=$?"
git -C $ROUTER_REPO diff --stat -- rust
exit 0
