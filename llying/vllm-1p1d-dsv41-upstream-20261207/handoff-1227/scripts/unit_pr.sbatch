#!/usr/bin/env bash
#SBATCH -J lyl-nogpu-unit-pr
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH --gres gpu:2
#SBATCH -c 32
#SBATCH --mem 200G
#SBATCH -t 00:55:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w-up/logs/upr-%j.out
# Unit tests and ruff of the prepared PR updates (local branches up/72397 = main + Yiranwu/vllm#6 + the lookahead, up/72384 =
# main merged), vllm/*.py of each over the 12-25 nightly; main itself on the same files as the control.
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up; source $W/scripts/env.sh; G=${ROCR_VISIBLE_DEVICES:?}; R=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/vllm
trap 'docker ps -a --format "{{.Names}}" | grep "^lyl-dsv41-uq-" | xargs -r docker rm -f > /dev/null 2>&1' EXIT TERM INT
IMG=vllm/vllm-openai-rocm@sha256:59fa59d672fc96b8a771e070bc4990b307d5b7995661430a6e8542d4c799e43a; pull_image $IMG > /dev/null 2>&1
K=tests/v1/kv_connector/unit; S="tests/v1/core/test_scheduler.py tests/v1/core/test_async_scheduler.py tests/v1/core/test_dp_prefill_hold.py tests/v1/core/test_prefix_caching.py tests/v1/core/test_priority_scheduler_random.py tests/v1/core/test_priority_preemption_bug.py $K/test_multi_connector.py $K/test_umbp_async_lookup.py $K/test_umbp_hybrid.py $K/test_mooncake_connector.py"
MAIN=$(git -C $R rev-parse origin/main)
run() { echo "== $1"; bash $W/scripts/unit_quick.sh "$2" $G $W/logs/int1225/upr-$SLURM_JOB_ID-$1 $3; }
lint() { mapfile -t F < <(git -C $R diff --name-only --diff-filter=AMR $2 $3 -- '*.py'); docker run --rm --name lyl-dsv41-uq-lint --network=host -v $W/logs/int1225/upr-$SLURM_JOB_ID-$1/tree:/src:ro -w /src --entrypoint bash $IMG -c 'pip install -q --break-system-packages ruff==0.17.2 > /dev/null 2>&1; ruff check --no-cache "$@" | tail -3; ruff format --check --no-cache "$@" | tail -3' _ "${F[@]}"; }
run 72397 $(git -C $R rev-parse up/72397) "$S"; lint 72397 $MAIN up/72397
run 72384 $(git -C $R rev-parse up/72384) "tests/kernels/core/test_uva.py tests/distributed/test_engram_dp_shard.py"; lint 72384 $MAIN up/72384
run main $MAIN "$S tests/kernels/core/test_uva.py tests/distributed/test_engram_dp_shard.py"
echo "UPR DONE"
