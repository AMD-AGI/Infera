#!/usr/bin/env bash
#SBATCH -J lyl-nogpu-unit-quick
#SBATCH -p amd-spur-v2
#SBATCH -N 1
#SBATCH --gres gpu:2
#SBATCH -c 32
#SBATCH --mem 200G
#SBATCH -t 00:55:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w-up/logs/uq-%j.out
# The tests that failed in cr-INT-unit-9e7bdcbdaa-1225T1700, on REV and (same files) on the nightly as shipped. Under 1 h:
# the full run was cancelled from outside after 77 min of mostly idle GPUs.
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up; source $W/scripts/env.sh; G=${ROCR_VISIBLE_DEVICES:?}
trap 'docker ps -a --format "{{.Names}}" | grep "^lyl-dsv41-uq-" | xargs -r docker rm -f > /dev/null 2>&1' EXIT TERM INT
pull_image vllm/vllm-openai-rocm@sha256:59fa59d672fc96b8a771e070bc4990b307d5b7995661430a6e8542d4c799e43a > /dev/null 2>&1
K=tests/v1/kv_connector/unit; T="$K/test_umbp_async_lookup.py $K/test_umbp_hybrid.py tests/v1/worker/test_gpu_model_runner_v2.py tests/utils_/test_torch_utils.py tests/v1/worker/test_gpu_input_batch_v2.py tests/v1/core/test_priority_preemption_bug.py tests/kernels/core/test_uva.py $K/test_multi_connector.py"
echo "== REV $REV"; bash $W/scripts/unit_quick.sh $REV $G $W/logs/int1225/uq-$SLURM_JOB_ID-pr $T tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch_dsv4.py $K/test_mooncake_connector_hma.py
echo "== control"; bash $W/scripts/unit_quick.sh 22b45754ab $G $W/logs/int1225/uq-$SLURM_JOB_ID-ctrl $T $K/test_mooncake_connector_hma.py
echo "UQ DONE"
